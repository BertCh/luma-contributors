import{rt as e}from"./dist-DkmyNt-b.js";import{a as t,i as n,o as r,r as i,s as a}from"./analysis-validation-error-CvcPbFHS.js";import{i as o}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{a as s,c,i as l,n as u,o as d,r as f,s as p,t as m}from"./matrix4-buJm9YMK.js";import{a as h,i as g,n as _,r as v,s as y,t as b}from"./vec3-Boo0XhHR.js";import{l as x,s as S}from"./gl-matrix-extras-Bk2krfqX.js";import{t as C}from"./gpu-sort-DJW-ayr2.js";import{d as w,f as T,g as E,h as D,m as O,n as k,y as A}from"./construction-snapshot-DoJVhTks.js";import{t as j}from"./gpu-bvh-Wy3tTKzy.js";import{b as M}from"./spatial-context-DmS4L1rK.js";import{a as N}from"./spatial-frame-DJCrTFVk.js";import{C as P,D as F,I as ee,M as te,N as I,_ as L,j as R,m as z,t as B,v as V,x as H}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as U}from"./packed-readback-DQonB8Q8.js";import{a as ne,n as re}from"./raster-grid-metadata-DO6MhI3g.js";import{t as ie}from"./reaction-diffusion-grid-B32UFWv_.js";import{p as ae,r as oe}from"./wgsl-common-BKrfDSni.js";import{n as se}from"./counter-random-stream-numerics-D9bpSWwl.js";import{a as ce,r as le}from"./philox-random-CF1QEW4n.js";import{d as W,o as ue,s as G,t as de}from"./wgsl-kernel-nodes-fscJqtt3.js";import{A as fe,B as pe,V as me}from"./pointer-overlay-BrluZLp7.js";import{n as he}from"./define-run-CmSjKmXo.js";import{St as ge}from"./entry-preview-BpX85BBF.js";function _e(e){return e[0]=0,e[1]=0,e[2]=0,e[3]=1,e}function ve(e,t,n){n*=.5;let r=Math.sin(n);return e[0]=r*t[0],e[1]=r*t[1],e[2]=r*t[2],e[3]=Math.cos(n),e}function ye(e,t,n){let r=t[0],i=t[1],a=t[2],o=t[3],s=n[0],c=n[1],l=n[2],u=n[3];return e[0]=r*u+o*s+i*l-a*c,e[1]=i*u+o*c+a*s-r*l,e[2]=a*u+o*l+r*c-i*s,e[3]=o*u-r*s-i*c-a*l,e}function be(e,t,n){n*=.5;let r=t[0],i=t[1],a=t[2],o=t[3],s=Math.sin(n),c=Math.cos(n);return e[0]=r*c+o*s,e[1]=i*c+a*s,e[2]=a*c-i*s,e[3]=o*c-r*s,e}function xe(e,t,n){n*=.5;let r=t[0],i=t[1],a=t[2],o=t[3],s=Math.sin(n),c=Math.cos(n);return e[0]=r*c-a*s,e[1]=i*c+o*s,e[2]=a*c+r*s,e[3]=o*c-i*s,e}function Se(e,t,n){n*=.5;let r=t[0],i=t[1],a=t[2],o=t[3],s=Math.sin(n),c=Math.cos(n);return e[0]=r*c+i*s,e[1]=i*c-r*s,e[2]=a*c+o*s,e[3]=o*c-a*s,e}function Ce(e,t){let n=t[0],r=t[1],i=t[2];return e[0]=n,e[1]=r,e[2]=i,e[3]=Math.sqrt(Math.abs(1-n*n-r*r-i*i)),e}function we(e,t,n,r){let i=t[0],a=t[1],o=t[2],s=t[3],c=n[0],l=n[1],u=n[2],d=n[3],f,p,m,h,g;return f=i*c+a*l+o*u+s*d,f<0&&(f=-f,c=-c,l=-l,u=-u,d=-d),1-f>1e-6?(p=Math.acos(f),g=Math.sin(p),m=Math.sin((1-r)*p)/g,h=Math.sin(r*p)/g):(m=1-r,h=r),e[0]=m*i+h*c,e[1]=m*a+h*l,e[2]=m*o+h*u,e[3]=m*s+h*d,e}function Te(e,t){let n=t[0],r=t[1],i=t[2],a=t[3],o=n*n+r*r+i*i+a*a,s=o?1/o:0;return e[0]=-n*s,e[1]=-r*s,e[2]=-i*s,e[3]=a*s,e}function Ee(e,t){return e[0]=-t[0],e[1]=-t[1],e[2]=-t[2],e[3]=t[3],e}function De(e,t){let n=t[0]+t[4]+t[8],r;if(n>0)r=Math.sqrt(n+1),e[3]=.5*r,r=.5/r,e[0]=(t[5]-t[7])*r,e[1]=(t[6]-t[2])*r,e[2]=(t[1]-t[3])*r;else{let n=0;t[4]>t[0]&&(n=1),t[8]>t[n*3+n]&&(n=2);let i=(n+1)%3,a=(n+2)%3;r=Math.sqrt(t[n*3+n]-t[i*3+i]-t[a*3+a]+1),e[n]=.5*r,r=.5/r,e[3]=(t[i*3+a]-t[a*3+i])*r,e[i]=(t[i*3+n]+t[n*3+i])*r,e[a]=(t[a*3+n]+t[n*3+a])*r}return e}var Oe=u,ke=p,Ae=f,je=s,Me=l,Ne=c,Pe=d,Fe=(function(){let e=b(),t=g(1,0,0),n=g(0,1,0);return function(r,i,a){let o=v(i,a);return o<-.999999?(_(e,t,i),h(e)<1e-6&&_(e,n,i),y(e,e),ve(r,e,Math.PI),r):o>.999999?(r[0]=0,r[1]=0,r[2]=0,r[3]=1,r):(_(e,i,a),r[0]=e[0],r[1]=e[1],r[2]=e[2],r[3]=1+o,Pe(r,r))}})();function Ie(e,t,n,r){if(t.length!==4||n.length!==4||[...Array.from(t),...Array.from(n),r].some(e=>!Number.isFinite(e)))throw RangeError(`Expected finite quaternions and step`);if(t.length!==4||r<0)throw RangeError(`Expected quaternions and a nonnegative step`);let i=Math.max(...Array.from(t,Math.abs)),a=Math.max(...Array.from(n,Math.abs));if(!i||!a)throw RangeError(`Zero quaternion`);let o=Array.from(t,e=>e/i),s=Array.from(n,e=>e/a),c=Math.hypot(...o),l=Math.hypot(...s);for(let e=0;e<4;e++)o[e]/=c,s[e]/=l;let u=o.reduce((e,t,n)=>e+t*s[n],0),d=2*Math.acos(Math.min(1,Math.abs(u)));if(e.length<4)throw RangeError(`Result buffer is too short`);return we(e,o,s,d===0?0:Math.min(1,r/d)),e}var Le=class extends x{constructor(e=0,t=0,n=0,r=1){super(-0,-0,-0,-0),Array.isArray(e)&&arguments.length===1?this.copy(e):this.set(e,t,n,r)}copy(e){return this[0]=e[0],this[1]=e[1],this[2]=e[2],this[3]=e[3],this.check()}set(e,t,n,r){return this[0]=e,this[1]=t,this[2]=n,this[3]=r,this.check()}fromObject(e){return this[0]=e.x,this[1]=e.y,this[2]=e.z,this[3]=e.w,this.check()}fromMatrix3(e){return De(this,e),this.check()}fromEuler(e){switch(this.identity(),e.order){case`xyz`:return this.rotateX(e.x).rotateY(e.y).rotateZ(e.z);case`yxz`:return this.rotateY(e.y).rotateX(e.x).rotateZ(e.z);case`zxy`:return this.rotateZ(e.z).rotateX(e.x).rotateY(e.y);case`zyx`:return this.rotateZ(e.z).rotateY(e.y).rotateX(e.x);case`yzx`:return this.rotateY(e.y).rotateZ(e.z).rotateX(e.x);case`xzy`:return this.rotateX(e.x).rotateZ(e.z).rotateY(e.y);default:throw Error(`Unknown Euler angle order`)}}fromAxisRotation(e,t){return ve(this,e,t),this.check()}rotateTowards(e,t){return Ie(this,this,e,t)}identity(){return _e(this),this.check()}setAxisAngle(e,t){return this.fromAxisRotation(e,t)}get ELEMENTS(){return 4}get x(){return this[0]}set x(e){this[0]=S(e)}get y(){return this[1]}set y(e){this[1]=S(e)}get z(){return this[2]}set z(e){this[2]=S(e)}get w(){return this[3]}set w(e){this[3]=S(e)}len(){return Me(this)}lengthSquared(){return Ne(this)}dot(e){return Ae(this,e)}rotationTo(e,t){return Fe(this,e,t),this.check()}add(e){return Oe(this,this,e),this.check()}calculateW(){return Ce(this,this),this.check()}conjugate(){return Ee(this,this),this.check()}invert(){return Te(this,this),this.check()}lerp(e,t,n){return n===void 0?this.lerp(this,e,t):(je(this,e,t,n),this.check())}multiplyRight(e){return ye(this,this,e),this.check()}multiplyLeft(e){return ye(this,e,this),this.check()}normalize(){let e=this.len(),t=e>0?1/e:0;return this[0]*=t,this[1]*=t,this[2]*=t,this[3]*=t,e===0&&(this[3]=1),this.check()}rotateX(e){return be(this,this,e),this.check()}rotateY(e){return xe(this,this,e),this.check()}rotateZ(e){return Se(this,this,e),this.check()}scale(e){return ke(this,this,e),this.check()}slerp(e,t,n){let r,i,a;switch(arguments.length){case 2:r=this,i=e,a=t;break;default:r=e,i=t,a=n}return we(this,r,i,a),this.check()}lengthSq(){return this.lengthSquared()}setFromAxisAngle(e,t){return this.setAxisAngle(e,t)}premultiply(e){return this.multiplyLeft(e)}multiply(e){return this.multiplyRight(e)}};function K(e,t){let{bindings:n={},...r}=t;return{kernel:new o(e,r),bindings:{...n}}}async function q(e,t){let{bindings:n={},...r}=t;return{kernel:await o.createAsync(e,r),bindings:{...n}}}function Re(e,t){if(!Number.isFinite(e)||e<0)throw Error(`Invalid body mass`);if(t.type===`sphere`){if(!(t.radius>0)||!Number.isFinite(t.radius))throw Error(`Invalid sphere radius`);let n=.4*e*t.radius**2;return[n,n,n]}if(t.halfExtents.some(e=>!(e>0)||!Number.isFinite(e)))throw Error(`Invalid box extents`);let[n,r,i]=t.halfExtents;return[e*(r**2+i**2)/3,e*(n**2+i**2)/3,e*(n**2+r**2)/3]}function ze(e){let t=new DataView(new ArrayBuffer(4)),n=e.map(e=>e.map(e=>{t.setFloat32(0,e);let n=t.getUint32(0),r=n>>>23&255;return{mantissa:BigInt(n&8388607|(r?8388608:0))*(n>>>31?-1n:1n),exponent:r?r-150:-149}})),r=128;for(let e of n)for(let t of e)t.mantissa!==0n&&(r=Math.min(r,t.exponent));let i=n.map(e=>e.map(e=>e.mantissa===0n?0n:e.mantissa<<BigInt(e.exponent-r)));return(e,t,n,r)=>{let a=i[e],o=i[t].map((e,t)=>e-a[t]),s=i[n].map((e,t)=>e-a[t]),c=i[r].map((e,t)=>e-a[t]),l=(o[1]*s[2]-o[2]*s[1])*c[0]+(o[2]*s[0]-o[0]*s[2])*c[1]+(o[0]*s[1]-o[1]*s[0])*c[2];return l>0n?1:l<0n?-1:0}}var J=34028230607370965e22,Be=8;function Ve(e,t){let n=e*t;if(!Number.isSafeInteger(e)||!Number.isSafeInteger(t)||e<2||t<2||n>1e6)throw Error(`Invalid height-field grid`);let r=new Map,i=e=>{if(e<=Be)return 1;let t=r.get(e);if(t!==void 0)return t;let n=Math.floor(e/2),a=i(n)+i(e-n);return r.set(e,a),a},a=i(e-1)*(t-1);return 8+Math.ceil(n/4)*4+(2*a-1)*12}function He(e){let{width:t,height:n,heights:r,validity:i,diagonal:a=`00-11`}=e,o=t*n;if(!Number.isSafeInteger(t)||!Number.isSafeInteger(n)||t<2||n<2||o>1e6||r&&r.length!==o||i&&i.length!==o||a!==`00-11`&&a!==`10-01`)throw Error(`Invalid height-field grid`);let s=(e.origin??[0,0]).map(Math.fround),c=(e.columnStep??[1,0]).map(Math.fround),l=(e.rowStep??[0,1]).map(Math.fround),u=c[0]*l[1]-c[1]*l[0],d=[0,1].map(e=>Math.abs(s[e])+Math.abs(c[e])*(t-1)+Math.abs(l[e])*(n-1));if(s.length!==2||c.length!==2||l.length!==2||![...s,...c,...l,...d].every(e=>Number.isFinite(Math.fround(e)))||Math.abs(u)<=1e-7*Math.hypot(...c)*Math.hypot(...l))throw Error(`Invalid height-field transform`);let f=d.map(e=>e*2**-21),p=2+Math.ceil(o/4),m=Array(p*4).fill(J);m.splice(0,8,...c,...l,...s,t,Number(a===`10-01`)+2*Number(u<0));for(let e=0;r&&e<o;e++){if(i?.[e]===0||!Number.isFinite(r[e]))continue;let t=Math.fround(r[e]);if(!Number.isFinite(t)||t===J)throw Error(`Height-field sample exceeds float32 range`);m[8+e]=t}let h=(e,n,r,i)=>{let o=m.length;m.push(0,0,0,0,0,0,0,0,0,0,0,0);let u=1/0,d=-1/0;if(i===1&&r<=Be){let i=n*t+e;for(let e=0;e<r;e++){let n=8+i+e,r=m[n],o=m[n+1],s=m[n+t],c=m[n+t+1],l=a===`00-11`?[r,o,c,r,c,s]:[r,o,s,o,c,s];for(let e=0;e<6;e+=3){let t=l[e],n=l[e+1],r=l[e+2];t!==J&&n!==J&&r!==J&&(u=Math.min(u,t,n,r),d=Math.max(d,t,n,r))}}m[o+7]=u<=d?r*2:0,m[o+8]=2*(n*(t-1)+e)}else{let t,a;if(r>Be&&(i===1||r>=i*Be)){let o=Math.floor(r/2);t=h(e,n,o,i),a=h(e+o,n,r-o,i)}else{let o=Math.floor(i/2);t=h(e,n,r,o),a=h(e,n+o,r,i-o)}u=Math.min(m[t+2],m[a+2]),d=Math.max(m[t+6],m[a+6])}if(u<=d)for(let t=0;t<2;t++){let a=s[t]+e*c[t]+n*l[t],u=r*c[t],d=i*l[t];m[o+t]=a+Math.min(0,u)+Math.min(0,d)-f[t],m[o+4+t]=a+Math.max(0,u)+Math.max(0,d)+f[t]}return m[o+2]=u,m[o+6]=d,m[o+3]=(m.length-p*4)/12,o},g=h(0,0,t-1,n-1),_=m[g+2]<=m[g+6];for(let e=g;e<m.length;e+=12)m[e+2]>m[e+6]&&(m[e+2]=1,m[e+6]=-1);let v=_?[0,1,2].map(e=>Math.max(Math.abs(m[g+e]),Math.abs(m[g+4+e]))):[0,0,0];if(!v.every(e=>Number.isFinite(Math.fround(e))))throw Error(`Height-field bounds exceed float32 range`);return{data:m,extent:v,nodeOffset:p,nodeCount:_?(m.length-g)/12:0,triangleCount:_?(t-1)*(n-1)*2:0}}function Ue(e,t){if(!t.length)return e;let n=new Map,r=[],i=[],a=(e,t)=>{let r=n.get(e.slot);r||(r=new Map,n.set(e.slot,r));let i=e.index(t),{field:a,position:o}=e.tile,s=a.heights?.[i]??NaN,c=Math.hypot(...e.step),l=r.get(i);return l?l.spacing=Math.max(l.spacing,c):(l={parent:null,value:s+o[2],valid:Number.isFinite(s)&&a.validity?.[i]!==0,spacing:c,slot:e.slot,index:i},r.set(i,l)),l};for(let n of t){let t=We(e,n.first,n.firstEdge),o=We(e,n.second,n.secondEdge);if(t.slot===o.slot)throw Error(`Terrain seam requires distinct tiles`);let s=Math.hypot(...t.step),c=Math.hypot(...o.step),l=s>=c,u=l?t:o,d=l?o:t,f=Math.max(s,c),p=Math.min(s,c)/f;if(!Number.isFinite(p)||p<=0)throw Error(`Invalid terrain edge spacing`);let m=u.step.map(e=>e/f),h=d.origin.map((e,t)=>e-u.origin[t]),g=(h[0]*m[0]+h[1]*m[1])/f,_=(d.step[0]*m[0]+d.step[1]*m[1])/f,v=16*2**-52*Math.max(1,u.count,d.count,...u.origin.map(e=>Math.abs(e)/f),...d.origin.map(e=>Math.abs(e)/f)),y=(h[0]*m[1]-h[1]*m[0])/f,b=(d.step[0]*m[1]-d.step[1]*m[0])/f,x=Math.round(1/p);if(v>=p*.01||Math.max(Math.abs(y),Math.abs(y+b*(d.count-1)))>v||Math.abs(Math.abs(_)-1/x)*(d.count-1)>v||Math.abs(g*x-Math.round(g*x))>v*x)throw Error(`Terrain seam requires collinear nested sample lattices`);let S=Math.round(g*x),C=Math.sign(_),w=S+C*(d.count-1),T=Math.max(0,Math.min(S,w)),E=Math.min((u.count-1)*x,Math.max(S,w));if(E<=T||T%x!==0||E%x!==0)throw Error(`Terrain seam overlap must start and end at common sample knots`);for(let e=T;e<=E;e++){let t=a(d,(e-S)*C),n=Math.floor(e/x),o=a(u,n),s=e%x;s===0?i.push([t,o]):r.push({fine:t,lower:o,upper:a(u,n+1),fraction:s/x})}}for(let[e,t]of i)Ke(e,t);let o=new Map;for(let e of r){let t=Ge(e.fine),n=o.get(t)??[];n.push(e),o.set(t,n)}let s=new Map,c=new Set,l=e=>{let t=Ge(e),n=s.get(t);if(n!==void 0)return n;if(c.has(t))throw Error(`Cyclic terrain seam constraints`);c.add(t);let r=o.get(t),i=t.valid?t.value:NaN;if(t.valid&&r){let e;for(let t of r){let n=l(t.lower),r=n+(l(t.upper)-n)*t.fraction;if(!Number.isFinite(r)){e=NaN;break}if(e!==void 0&&Math.abs(e-r)>16*2**-52*Math.max(1,Math.abs(e),Math.abs(r)))throw Error(`Incompatible terrain junction heights`);e=r}i=e}return c.delete(t),s.set(t,i),i},u=new Map(e);for(let[t,r]of n){let n=e.get(t),{field:i,position:a}=n;if(!i.heights)continue;let o;for(let e of r.values()){let t=l(e)-a[2];(o||!Object.is(t,i.heights[e.index]))&&(o??=Float64Array.from(i.heights),o[e.index]=t)}o&&u.set(t,{...n,field:{...i,heights:o}})}return u}function We(e,t,n){let r=e.get(t);if(!r||!r.field.heights)throw Error(`Terrain seam requires two loaded height fields`);let{field:i,position:a}=r;if(!Number.isSafeInteger(i.width)||!Number.isSafeInteger(i.height)||i.width<2||i.height<2||i.width*i.height>1e6||i.heights?.length!==i.width*i.height||!a.every(Number.isFinite))throw Error(`Invalid terrain seam tile`);let o=i.origin??[0,0],s=i.columnStep??[1,0],c=i.rowStep??[0,1],l=n===`first-row`||n===`last-row`,u=n===`last-row`?i.height-1:0,d=n===`last-column`?i.width-1:0;return{slot:t,tile:r,origin:[a[0]+o[0]+d*s[0]+u*c[0],a[1]+o[1]+d*s[1]+u*c[1]],step:l?s:c,count:l?i.width:i.height,index:l?e=>u*i.width+e:e=>e*i.width+d}}function Ge(e){let t=e;for(;t.parent;)t=t.parent;for(;e.parent;){let n=e.parent;e.parent=t,e=n}return t}function Ke(e,t){let n=Ge(e),r=Ge(t);if(n===r)return;let i=n.spacing>r.spacing||n.spacing===r.spacing&&n.slot<r.slot,a=i?n:r,o=i?r:n;a.valid&&=o.valid,o.parent=a}var qe=class{world;loadQueue;controller;ready;resident={keys:new Map,source:new Map,stitched:new Map};constructor(e,t,n=new Je(t)){this.world=e,this.loadQueue=n}async prepare(e){let t=new Map;for(let{collider:n,key:r}of e.tiles){if(!Number.isSafeInteger(n)||n<0||t.has(n)||!r)throw Error(`Invalid terrain window slot`);t.set(n,r)}let n=e.seams?.map(e=>({...e}))??[];for(let e of n)if(!t.has(e.first)||!t.has(e.second))throw Error(`Terrain seam references an absent slot`);this.controller?.abort(),this.ready=void 0;let r=new Set(t.values());this.loadQueue.setDemand(this,new Set([...this.resident.source.keys(),...r]));let i=new AbortController;this.controller=i;let a=i.signal,o=new Promise(e=>{a.addEventListener(`abort`,()=>e(!1),{once:!0})}),s=this.resident.source,c=async()=>{let e=new Map(await Promise.all([...r].map(async e=>[e,s.get(e)??await this.loadQueue.getLoad(e)])));if(a.aborted)return!1;let i=Ue(new Map(Array.from(t,([t,n])=>[t,e.get(n)])),n);return this.ready={keys:t,source:e,stitched:i},!0};try{return await Promise.race([c(),o])}catch(e){if(a.aborted)return!1;throw this.cancel(),e}finally{this.controller===i&&(this.controller=void 0)}}apply(){let e=this.getPreparedEdits();return e?(e.length&&this.world.setHeightFieldTiles(e),this.commitPreparedWindow(),!0):!1}getPreparedEdits(){let e=this.ready;if(!e)return;let t=[];for(let n of this.resident.stitched.keys())e.keys.has(n)||t.push({collider:n,field:null});for(let[n,r]of e.stitched){let i=this.resident.stitched.get(n);this.resident.keys.get(n)===e.keys.get(n)&&Ye(i,r)||t.push({collider:n,field:r.field,position:r.position})}return t}commitPreparedWindow(){let e=this.ready;this.resident=e,this.ready=void 0,this.loadQueue.setDemand(this,new Set(e.source.keys()))}get residentTileCount(){return this.resident.keys.size}getTile(e){let t=this.resident.stitched.get(e);return t?structuredClone(t):null}cancel(){this.controller?.abort(),this.controller=void 0,this.ready=void 0,this.loadQueue.setDemand(this,new Set(this.resident.source.keys()))}clear(){this.cancel();let e=Array.from(this.resident.stitched.keys(),e=>({collider:e,field:null}));e.length&&this.world.setHeightFieldTiles(e),this.release()}release(){this.cancel(),this.loadQueue.setDemand(this,new Set),this.resident={keys:new Map,source:new Map,stitched:new Map}}},Je=class{props;activeLoads=0;loads=new Map;queued=new Map;maximumConcurrentLoads;demands=new Map;references=new Map;constructor(e){if(this.props=e,this.maximumConcurrentLoads=e.maximumConcurrentLoads??4,!Number.isSafeInteger(this.maximumConcurrentLoads)||this.maximumConcurrentLoads<1)throw Error(`Invalid terrain provider concurrency`)}setDemand(e,t){let n=this.demands.get(e);for(let e of t)n?.has(e)||this.references.set(e,(this.references.get(e)??0)+1);for(let e of n??[]){if(t.has(e))continue;let n=this.references.get(e)-1;if(n)this.references.set(e,n);else{this.references.delete(e);let t=this.loads.get(e);t&&this.abortLoad(t),this.loads.delete(e),this.queued.delete(e)}}t.size?this.demands.set(e,t):this.demands.delete(e)}getLoad(e){let t=this.loads.get(e);if(t)return t.tile;let n,r,i=new Promise((e,t)=>{n=e,r=t}),a={controller:new AbortController,tile:i,resolve:n,reject:r};return this.loads.set(e,a),this.queued.set(e,a),this.startQueuedLoads(),i}abortLoad(e){e.controller.abort(),e.reject(e.controller.signal.reason)}startQueuedLoads(){for(let[e,t]of this.queued){if(this.activeLoads>=this.maximumConcurrentLoads)break;this.queued.delete(e),this.activeLoads++;let{signal:n}=t.controller;Promise.resolve().then(()=>(n.throwIfAborted(),this.props.provider.loadTile(e,n))).then(e=>t.resolve(structuredClone(e))).catch(n=>{this.loads.get(e)===t&&this.loads.delete(e),t.reject(n)}).finally(()=>{this.activeLoads--,this.startQueuedLoads()})}}};function Ye(e,t){if(e===t)return!0;let n=e?.field.heights,r=t.field.heights;return n?.length===r?.length&&(!n||n.every((e,t)=>Object.is(e,r[t])))}function Xe(e){if(e.type===`convex-hull`||e.type===`triangle-mesh`)return e.geometry;if(e.type===`height-field`)return{volume:0,center:[0,0,0],tensor:Array(9).fill(0)};if(e.type===`plane`){if([e.sizeX,e.sizeZ].some(e=>e!==void 0&&(!Number.isFinite(e)||e<=0)))throw Error(`Invalid plane extent`);return{volume:0,center:[0,0,0],tensor:Array(9).fill(0)}}if(e.type===`sphere`||e.type===`box`){let t=Re(1,e),n=e.type===`sphere`?4*Math.PI*e.radius**3/3:8*e.halfExtents[0]*e.halfExtents[1]*e.halfExtents[2];return{volume:n,center:[0,0,0],tensor:[t[0]*n,0,0,0,t[1]*n,0,0,0,t[2]*n]}}let{height:t,radiusBottom:n,radiusTop:r}=e;if(![t,n,r].every(Number.isFinite)||t<=0||Math.min(n,r)<0||Math.max(n,r)<=0)throw Error(`Invalid tapered shape`);let i=[],a=(e,t,n,r)=>i.push({lower:n,upper:r,radiusSquared:[t*t-e*e,2*e,-1]}),o=(e,t,n,r)=>{let a=(r-n)/(t-e),o=n-a*e;i.push({lower:e,upper:t,radiusSquared:[o*o,2*o*a,a*a]})};if(e.type===`cylinder`)o(-t/2,t/2,n,r);else if(Math.abs(r-n)>=t){let e=r>=n,i=e?t/2:-t/2,o=e?r:n;a(i,o,i-o,i+o)}else{let e=(r-n)/t,i=Math.sqrt(1-e*e),s=-t/2-n*e,c=t/2-r*e;a(-t/2,n,-t/2-n,s),o(s,c,n*i,r*i),a(t/2,r,c,t/2+r)}let s=(e,t,n,r=0)=>e.reduce((e,i,a)=>e+i*(n**(a+r+1)-t**(a+r+1))/(a+r+1),0),c=0,l=0,u=0,d=0;for(let{lower:e,upper:t,radiusSquared:n}of i){let r=[,,,,,].fill(0);for(let e=0;e<3;e++)for(let t=0;t<3;t++)r[e+t]+=n[e]*n[t];c+=Math.PI*s(n,e,t),l+=Math.PI*s(n,e,t,1),u+=Math.PI*s(r,e,t)/2,d+=Math.PI*(s(n,e,t,2)+s(r,e,t)/4)}let f=l/c;return d-=c*f*f,{volume:c,center:[0,f,0],tensor:[d,0,0,0,u,0,0,0,d]}}var Ze=`
struct WorldBox { position:vec4f, rotation:vec4f, velocity:vec4f, spin:vec4f,
  inverseInertia:vec4f, principal:vec4f, shape:vec4f, offset:vec4f, localRotation:vec4f, material:vec4f }
`;function Qe(t,n,r,i,a){let o=i.length,s=!!r.colliders,c=t.createTransientBuffer({id:n+`-articulation-boxes`,byteLength:(o+(s?Math.ceil(o/8):0))*160,usage:e.STORAGE}),l=e=>{let r=e?[`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`]:[`velocities`,`angularVelocities`,`sleepStates`],l=[`boxes`,...r],u=[c,...r.map(e=>a.find(t=>t.name===e).resource)],d=l.map((t,n)=>e?n===0:n!==0),f={attributes:[],bindings:l.map((e,t)=>({name:e,location:t,group:0,type:d[t]?`storage`:`read-only-storage`}))},p={source:Ze+l.map((e,t)=>`@group(0) @binding(${t}) var<storage,${d[t]?`read_write`:`read`}> ${e}:array<${t===0?`WorldBox`:`vec4f`}>;`).join(`
`)+(s?`const bodyOrder=array<u32,${o}>(${Array.from(i,e=>e+`u`).join(`,`)});
      var<workgroup> lower:array<vec3f,8>;var<workgroup> upper:array<vec3f,8>;`:``)+`@compute @workgroup_size(${s?8:64}) fn main(@builtin(global_invocation_id) invocation:vec3u,@builtin(local_invocation_index) lane:u32){
      let row=invocation.x;
      ${s&&e?`lower[lane]=vec3f(1e30);upper[lane]=vec3f(-1e30);`:``}
      if(row<${o}u){let i=${s?`bodyOrder[row]`:`row`};
      ${e?`let collider=${o*3}u+6u*i;
      boxes[row]=WorldBox(positions[i],orientations[i],velocities[i],angularVelocities[i],bodies[3u*i],bodies[3u*i+1u],bodies[collider],bodies[collider+1u],bodies[collider+2u],bodies[collider+3u]);`:`if(any(boxes[row].velocity.xyz!=velocities[i].xyz)||any(boxes[row].spin.xyz!=angularVelocities[i].xyz)){
        velocities[i]=boxes[row].velocity;angularVelocities[i]=boxes[row].spin;sleepStates[i]=vec4f(0,0,sleepStates[i].zw);
      }`}
    }
    ${s&&e?`if(row<${o}u){
      let box=boxes[row]; let q=box.rotation;let v=box.offset.xyz;
      let center=box.position.xyz+v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);
      let extent=vec3f(length(box.shape.xyz)+0.001);
      lower[lane]=center-extent;upper[lane]=center+extent;
      boxes[row].material.w=f32(bodyOrder[row]);
    }
    workgroupBarrier();
    if(lane==0u){var lo=lower[0];var hi=upper[0];for(var j=1u;j<8u;j++){lo=min(lo,lower[j]);hi=max(hi,upper[j]);}
    boxes[${o}u+row/8u].position=vec4f(lo,0);boxes[${o}u+row/8u].shape=vec4f(hi,0);}`:``}
    }`,shaderLayout:f},m=e=>({encode:({computePass:t,getBuffer:n})=>{let r={};l.forEach((e,t)=>{r[e]=n(u[t])}),e.kernel.dispatch(t,{bindings:r,x:Math.ceil(o/(s?8:64))})},destroy:()=>e.kernel.destroy()});t.addComputePass({id:n+(e?`-gather-boxes`:`-apply-pad-impulses`),resources:u.map((e,t)=>({buffer:e,usage:d[t]?`storage-read-write`:`storage-read`})),compile:({device:e})=>m(K(e,p)),compileAsync:async({device:e})=>m(await q(e,p))})};l(!0),r.tree.addToGraph(t,{boxes:c,count:o,pads:r.pads,colliders:r.colliders,friction:r.friction}),l(!1)}function $e(t,n,r,i,a,o,s,c){let l=[{name:`positions`,count:i,stride:1,offset:0,contacts:!1},{name:`targets`,count:i,stride:2,offset:0,contacts:!1},{name:`manifolds`,count:o*4,stride:0,offset:0,contacts:!0},{name:`trigger-previous`,count:a,stride:1,offset:0,contacts:!1},{name:`contact-events`,count:s,stride:4,offset:3,contacts:!1}],u=[],d=t.createBuffer({data:new Float32Array([...c,0]),usage:e.UNIFORM|e.COPY_DST});try{let e=t.createCommandEncoder(),i=e.beginComputePass();for(let e of l){let a=r.find(t=>t.id===`${n}-${e.name}`);if(!a||!e.count)continue;let o=Math.min(Math.ceil(e.count/64),t.limits.maxComputeWorkgroupsPerDimension),s=K(t,{source:`
@group(0) @binding(0) var<storage,read_write> values:array<vec4f>;
@group(0) @binding(1) var<uniform> shift:vec4f;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u) {
 let index=invocation.x+invocation.y*${o*64}u;
 if(index>=${e.count}u){return;}
 let address=${e.contacts?`(index/4u)*26u+(index%4u)*6u`:`${e.offset}u+index*${e.stride}u`};
 values[address]=vec4f(values[address].xyz-shift.xyz,values[address].w);
}`,shaderLayout:{bindings:[{name:`values`,group:0,location:0,type:`storage`},{name:`shift`,group:0,location:1,type:`uniform`}]},bindings:{values:a,shift:d}});u.push(s),s.kernel.dispatch(i,{bindings:s.bindings,x:o,y:Math.ceil(e.count/(o*64))})}i.end(),t.submit(e.finish())}finally{for(let e of u)e.kernel.destroy();d.destroy()}}function et(e,t,n,r=!1){if(!t||!n)return`
fn bodyScheduled(body:u32)->bool{return true;}
fn colliderScheduled(collider:u32)->bool{return true;}
fn scheduledBody(index:u32)->u32{return index;}
fn scheduledCollider(index:u32)->u32{return index;}
fn scheduledBodyCount()->u32{return BODY_COUNT;}
fn scheduledColliderCount()->u32{return COLLIDER_COUNT;}
`;let i=e/t;return`
const INSTANCE_COUNT:u32=${i}u;
const INSTANCE_BODIES:u32=${t}u;
const INSTANCE_COLLIDERS:u32=${n}u;
const INSTANCE_QUEUE:u32=${16+i*8}u;
@group(0) @binding(28) var<storage,read_write> ensemble:array<atomic<u32>>;
fn bodyScheduled(body:u32)->bool{return atomicLoad(&ensemble[16u+(body/INSTANCE_BODIES)*8u+1u])!=0u;}
fn colliderScheduled(collider:u32)->bool{return atomicLoad(&ensemble[16u+(collider/INSTANCE_COLLIDERS)*8u+1u])!=0u;}
fn scheduledBodyCount()->u32{return atomicLoad(&ensemble[0])*INSTANCE_BODIES;}
fn scheduledColliderCount()->u32{return atomicLoad(&ensemble[0])*INSTANCE_COLLIDERS;}
fn scheduledBody(index:u32)->u32{return atomicLoad(&ensemble[INSTANCE_QUEUE+index/INSTANCE_BODIES])*INSTANCE_BODIES+index%INSTANCE_BODIES;}
fn scheduledCollider(index:u32)->u32{return atomicLoad(&ensemble[INSTANCE_QUEUE+index/INSTANCE_COLLIDERS])*INSTANCE_COLLIDERS+index%INSTANCE_COLLIDERS;}
@compute @workgroup_size(64) fn ensembleClear(@builtin(global_invocation_id) invocation:vec3u){
 let instance=invocation.x;if(instance>=INSTANCE_COUNT){return;}
 atomicStore(&ensemble[16u+instance*8u+1u],0u);
 atomicStore(&ensemble[16u+instance*8u+4u],0u);
 if(instance==0u){atomicStore(&ensemble[0],0u);${r?`atomicStore(&meshTasks.count,0u);atomicStore(&meshTasks.overflow,0u);atomicStore(&meshTasks.unresolved,0u);atomicStore(&meshTasks.incomplete,0u);atomicStore(&targets.dispatch,0u);targets.vertical=1u;targets.depth=1u;`:``}}
}
@compute @workgroup_size(64) fn ensembleMark(@builtin(global_invocation_id) invocation:vec3u){
 let instance=invocation.x;if(instance>=INSTANCE_COUNT){return;}let offset=16u+instance*8u;
 // Controls must remain pending across disabled steps after the shared wake flag is consumed.
 if(atomicLoad(&ensemble[1])!=0u){atomicStore(&ensemble[offset+6u],1u);}
 if(atomicLoad(&ensemble[offset])==0u||atomicLoad(&ensemble[offset+7u])!=0u){return;}
 if(atomicLoad(&ensemble[offset+5u])!=0u||atomicLoad(&ensemble[offset+6u])!=0u||atomicLoad(&ensemble[1])!=0u){
  atomicStore(&ensemble[offset+1u],1u);atomicStore(&ensemble[offset+6u],0u);
 }
}
@compute @workgroup_size(64) fn ensembleCompact(@builtin(global_invocation_id) invocation:vec3u){
 let instance=invocation.x;if(instance>=INSTANCE_COUNT){return;}
 if(atomicLoad(&ensemble[16u+instance*8u+1u])!=0u){let slot=atomicAdd(&ensemble[0],1u);atomicStore(&ensemble[INSTANCE_QUEUE+slot],instance);}
}
@compute @workgroup_size(1) fn ensembleDispatch(){
 atomicStore(&ensemble[1],0u);
 atomicStore(&ensemble[4],(scheduledBodyCount()+63u)/64u);atomicStore(&ensemble[5],1u);atomicStore(&ensemble[6],1u);
 atomicStore(&ensemble[8],(scheduledColliderCount()+63u)/64u);atomicStore(&ensemble[9],1u);atomicStore(&ensemble[10],1u);
}
`}function tt(e){return e.replace(/@compute @workgroup_size\(64\) fn ensembleClear[\s\S]*?atomicStore\(&ensemble\[10\],1u\);\n}/,``).replace(`var<storage,read_write> ensemble:array<atomic<u32>>`,`var<storage,read> ensemble:array<u32>`).replace(/atomicLoad\(&ensemble\[([^\]]+)\]\)/g,`ensemble[$1]`)}function nt(e,t,n,r,i,a,o,s,c){let l={id:`${t}-ensemble-status`,source:`
@group(0) @binding(0) var<storage,read_write> ensemble:array<u32>;
@group(0) @binding(1) var<storage,read> statistics:array<u32>;
${c?`@group(0) @binding(4) var<storage,read> targets:array<u32>;`:``}
struct Body {inertia:vec4f,inertiaOrientation:vec4f,motion:vec4f}
@group(0) @binding(2) var<storage,read> bodies:array<Body>;
@group(0) @binding(3) var<storage,read> sleepStates:array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 let instance=invocation.x;if(instance>=${n}u){return;}
 let offset=16u+instance*8u;let sharedFault=statistics[1]!=0u||statistics[15]!=0u;
 ensemble[offset+4u]=select(0u,1u,sharedFault);
 if(ensemble[offset+1u]==0u){return;}
 ${c?`let localFailure=targets[${c.wordOffset}u+instance];`:`let localFailure=0u;`}
 if(localFailure!=0u&&!sharedFault){ensemble[offset+7u]=localFailure;}
 let failed=sharedFault||localFailure!=0u;
 var awake=failed;
 for(var local=0u;local<${r}u;local++){
  let body=instance*${r}u+local;let motion=bodies[body].motion.x;
  awake=awake||motion==2.0||(motion==1.0&&sleepStates[body].y<0.5);
 }
 ensemble[offset+5u]=select(0u,1u,awake);
 let counter=offset+select(2u,3u,failed);
 if(ensemble[counter]!=0xffffffffu){ensemble[counter]++;}
}`,shaderLayout:{bindings:[{name:`ensemble`,group:0,location:0,type:`storage`},{name:`statistics`,group:0,location:1,type:`read-only-storage`},{name:`bodies`,group:0,location:2,type:`read-only-storage`},{name:`sleepStates`,group:0,location:3,type:`read-only-storage`},...c?[{name:`targets`,group:0,location:4,type:`read-only-storage`}]:[]]},bindings:{ensemble:o.buffer,statistics:s.buffer,bodies:i.buffer,sleepStates:a.buffer,...c?{targets:c.buffer}:{}}},u=e=>({encode:({computePass:t})=>e.kernel.dispatch(t,{bindings:e.bindings,x:Math.ceil(n/64)}),destroy:()=>e.kernel.destroy()});e.addComputePass({id:l.id,workload:{commandCount:1},description:`Record per-instance participation and shared rollback status.`,resources:[{buffer:o.resource,usage:`storage-read-write`},{buffer:s.resource,usage:`storage-read`},{buffer:i.resource,usage:`storage-read`},{buffer:a.resource,usage:`storage-read`},...c?[{buffer:c.resource,usage:`storage-read`}]:[]],compile:({device:e})=>u(K(e,l)),compileAsync:async({device:e})=>u(await q(e,l))})}function rt(e,t,n){let r=t?`vehicle.rows`:`vehicle`;return`
struct Wheel { mount:vec4f, flags:vec4f, state:vec4f }
struct Vehicle { controls:vec4f, geometry:vec4f, tire:vec4f, indices:vec4u, wheels:array<Wheel,4>, poses:array<mat4x4f,4> }
@group(0) @binding(12) var<storage,read_write> vehicle:${t?`VehicleStorage`:`array<Vehicle>`};
${t?`struct VehicleStorage { rows:array<Vehicle,${e}>, terrain:array<vec4u,${e}> }`:``}
struct SuspensionContact { normal:vec3f, lever:vec3f, lengthNow:f32, load:f32 }
${n?`const VEHICLES_PER_INSTANCE:u32=${n}u;`:``}
@compute @workgroup_size(${n?64:1}) fn advanceVehicle(@builtin(global_invocation_id) invocation:vec3u) {
  var vehicleIndex=invocation.x;
  ${n?`if(invocation.x>=ensemble[0]*VEHICLES_PER_INSTANCE){return;} vehicleIndex=ensemble[INSTANCE_QUEUE+invocation.x/VEHICLES_PER_INSTANCE]*VEHICLES_PER_INSTANCE+invocation.x%VEHICLES_PER_INSTANCE;`:``}
  let settingsForVehicle=${r}[vehicleIndex];
  let chassis=settingsForVehicle.indices.x;
  let primaryTerrain=settingsForVehicle.indices.y;
  if(!dynamic(chassis)){return;}
  let rotation=orientations[chassis];
  let center=positions[chassis].xyz;
  let down=rotate(rotation,vec3f(0,0,-1));
  let radius=settingsForVehicle.geometry.x;
  let travel=settingsForVehicle.geometry.y;
  let timestep=settings.gravity.w;
  let wheelbase=bitcast<f32>(settingsForVehicle.indices.z);
  let antiRollRate=bitcast<f32>(settingsForVehicle.indices.w);
  var contacts:array<SuspensionContact,4>;
  var maximumSteeringOffset=0.0;
  for(var index=0u;index<4u;index++){
    let wheel=settingsForVehicle.wheels[index];
    maximumSteeringOffset=max(maximumSteeringOffset,abs(wheel.mount.y)*wheel.flags.x);
    let mount=center+rotate(rotation,wheel.mount.xyz-bodyCenter(chassis));
    contacts[index].lengthNow=travel;
    var found=false;
    for(var surfaceIndex=0u;surfaceIndex<${t?`4u`:`1u`};surfaceIndex++){
      var terrain=primaryTerrain;
      ${t?`if(surfaceIndex>0u){terrain=vehicle.terrain[vehicleIndex][surfaceIndex-1u];if(terrain==0xffffffffu){break;}}`:``}
      if(bodies.bodies[colliderBody(terrain)].motion.x!=0.0){continue;}
      let hit=sweepSphere(terrain,colliderLocal(terrain,mount-colliderPosition(terrain)),colliderLocal(terrain,down),travel,radius,false);
      if(hit.hit!=0u && hit.complete!=0u){
        let normal=rotate(colliderRotation(terrain),hit.normal);
        let support=dot(normal,-down);
        if(support>0.15 && (!found || hit.distance<contacts[index].lengthNow)){
          let lever=colliderPosition(terrain)+rotate(colliderRotation(terrain),hit.point)-center;
          let velocity=velocities[chassis].xyz+cross(angularVelocities[chassis].xyz,lever);
          let load=max(0.0,(travel-hit.distance)*settingsForVehicle.geometry.z-settingsForVehicle.geometry.w*dot(velocity,normal)/support);
          contacts[index]=SuspensionContact(normal,lever,hit.distance,load);
          found=true;
        }
      }
    }
  }
  // Transfer load within an axle without adding lift or pulling on an airborne tire.
  for(var left=0u;left<4u;left+=2u){
    let right=left+1u;
    if(contacts[left].load>0.0 && contacts[right].load>0.0){
      let transfer=(contacts[right].lengthNow-contacts[left].lengthNow)*antiRollRate;
      let bounded=clamp(transfer,-contacts[left].load,contacts[right].load);
      contacts[left].load+=bounded;
      contacts[right].load-=bounded;
    }
  }
  // Keep the center of the turn beyond the inside steered wheel on either side.
  let steeringLimit=min(1.5,atan2(0.9*wheelbase,max(maximumSteeringOffset,0.0001)));
  var impulse=vec3f(0);
  var torque=vec3f(0);
  for(var index=0u;index<4u;index++){
    let wheel=settingsForVehicle.wheels[index];
    let contact=contacts[index];
    var speed=wheel.state.x+settingsForVehicle.controls.x*settingsForVehicle.tire.y*wheel.flags.y*timestep/settingsForVehicle.tire.w;
    speed-=sign(speed)*min(abs(speed),settingsForVehicle.controls.z*settingsForVehicle.tire.z*timestep/settingsForVehicle.tire.w);
    var steering=settingsForVehicle.controls.y*wheel.flags.x;
    if(wheelbase>0.0){
      let reference=clamp(steering,-steeringLimit,steeringLimit);
      steering=atan2(sin(reference)*wheelbase,cos(reference)*wheelbase-wheel.mount.y*sin(reference));
    }
    let load=contact.load;
    if(load>0.0){
      let velocity=velocities[chassis].xyz+cross(angularVelocities[chassis].xyz,contact.lever);
      let heading=rotate(rotation,vec3f(cos(steering),sin(steering),0));
      let side=normalize(cross(contact.normal,heading));
      let forward=cross(side,contact.normal);
      let slip=vec2f(speed*radius-dot(velocity,forward),-dot(velocity,side));
      // Zero in the packed gain fields denotes the original vehicle defaults.
      let gains=select(vec2f(1.1,1.5),vec2f(wheel.mount.w,wheel.flags.z)-1.0,vec2f(wheel.mount.w,wheel.flags.z)>vec2f(0));
      let demand=slip*load*gains;
      var friction=demand*min(1.0,settingsForVehicle.tire.x*load/max(length(demand),0.0001));
      // Bound tire feedback so a light wheel cannot overshoot rolling speed in one step.
      let longitudinalLimit=abs(slip.x)*settingsForVehicle.tire.w/(radius*radius*timestep);
      friction.x=clamp(friction.x,-longitudinalLimit,longitudinalLimit);
      let change=(contact.normal*load+forward*friction.x+side*friction.y)*timestep;
      impulse+=change;
      torque+=cross(contact.lever,change);
      speed-=friction.x*radius*timestep/settingsForVehicle.tire.w;
    }
    let lengthNow=contact.lengthNow;
    let angle=wheel.state.y+speed*timestep;
    ${r}[vehicleIndex].wheels[index].flags.w=steering;
    ${r}[vehicleIndex].wheels[index].state=vec4f(speed,angle,lengthNow,load);
    let heading=vec3f(cos(steering),sin(steering),0);
    let axle=vec3f(-sin(steering),cos(steering),0);
    let vertical=vec3f(0,0,1);
    let hub=wheel.mount.xyz-vertical*lengthNow;
    ${r}[vehicleIndex].poses[index]=mat4x4f(vec4f(heading*cos(angle)-vertical*sin(angle),0),
      vec4f(axle,0),vec4f(heading*sin(angle)+vertical*cos(angle),0),vec4f(hub,1));
  }
  velocities[chassis]=vec4f(velocities[chassis].xyz+impulse*velocities[chassis].w,velocities[chassis].w);
  angularVelocities[chassis]=vec4f(angularVelocities[chassis].xyz+inverseInertia(chassis,torque),0);
  sleepStates[chassis]=vec4f(0);
}
`}function it(t,n,r,i,a,o,s,c,l,u){let d=e=>r.find(t=>t.id===`${n}-${e}`),f=[],p=0;for(let e=0;e<=o;e++)e<o&&!l.has(e)||(p<e&&f.push({name:`bodies`,offset:i*48+p*96,size:(e-p)*96,stride:o*96}),p=e+1);let m=[...[`positions`,`orientations`,`velocities`,`angular-velocities`,`sleep`].map(e=>({name:e,offset:0,size:a*16})),{name:`targets`,offset:0,size:a*32},{name:`bodies`,offset:0,size:a*48},...f,{name:`object-attributes`,offset:0,size:o*4},{name:`pose-metadata`,offset:0,size:a*48},...c?[{name:`vehicle`,offset:0,size:c*512}]:[]].filter(e=>d(e.name)),h=[],g=t.createBuffer({byteLength:32,usage:e.UNIFORM|e.COPY_DST}),_;try{let n=t.createCommandEncoder();for(let r of m){let i=t.createBuffer({byteLength:r.size,usage:e.COPY_SRC|e.COPY_DST});h.push(i),n.copyBufferToBuffer({sourceBuffer:d(r.name),sourceOffset:r.offset,destinationBuffer:i,size:r.size})}t.submit(n.finish());let r=d(`contact-history`),f=c?d(`vehicle`):null;_=K(t,{source:`
@group(0) @binding(0) var<uniform> settings:Settings;
struct Settings {selection:vec4u, shift:vec4f}
@group(0) @binding(6) var<storage,read_write> positions:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> metadata:array<u32>;
@group(0) @binding(2) var<storage,read_write> attributes:array<u32>;
@group(0) @binding(3) var<storage,read_write> manifolds:array<u32>;
@group(0) @binding(4) var<storage,read_write> targets:array<u32>;
${r?`@group(0) @binding(5) var<storage,read_write> history:array<u32>;`:``}
${f?`@group(0) @binding(7) var<storage,read_write> vehicle:array<u32>;`:``}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x+invocation.y*4194240u;let selection=settings.selection;
 if(index==0u){targets[${i*8+8+s*2}u+selection.x/${a}u]=0u;}
 if(index<${a}u){
  let body=selection.x+index;positions[body]=vec4f(positions[body].xyz-settings.shift.xyz,positions[body].w);
  for(var axis=0u;axis<3u;axis++){let address=body*8u+axis;targets[address]=bitcast<u32>(bitcast<f32>(targets[address])-settings.shift[axis]);}
 }
 if(index<${o}u){
  let collider=selection.y+index;let address=${i*12}u+collider*24u+7u;
  ${l.size?`if(!(bitcast<f32>(metadata[address+14u])<0.0&&metadata[address+15u]!=0u)){`:``}
  metadata[address]=bitcast<u32>(bitcast<f32>(metadata[address])+f32(selection.x));
  ${l.size?`}`:``}
  attributes[collider]=(attributes[collider]&0xffff0000u)|((attributes[collider]&0xffffu)+selection.x);
 }
 ${f?`if(index<${c}u){
  let address=(selection.x/${a}u*${c}u+index)*128u;
  vehicle[address+12u]+=selection.x;
  vehicle[address+13u]+=selection.y;
 }`:``}
 if(index>=${u??s}u){return;}
 ${u?`let pair=(selection.x/${a}u)*${u}u+index;`:`let pair=index;
 let key=targets[${i*8+8}u+pair*2u];
 if(key==0u||key==0xffffffffu){return;}
 let collider=manifolds[pair*104u+97u];
 if(collider<selection.y||collider>=selection.y+${o}u){return;}`}
 let address=pair*104u;
 for(var word=0u;word<104u;word++){manifolds[address+word]=0u;}
 targets[${i*8+8}u+pair*2u]=${u?`0u`:`0xffffffffu`};
 targets[${i*8+9}u+pair*2u]=0u;
 ${r?`for(var word=0u;word<4u;word++){history[pair*4u+word]=0u;}`:``}
}`,shaderLayout:{bindings:[{name:`settings`,group:0,location:0,type:`uniform`},{name:`positions`,group:0,location:6,type:`storage`},...f?[{name:`vehicle`,group:0,location:7,type:`storage`}]:[],...[`metadata`,`attributes`,`manifolds`,`targets`,...r?[`history`]:[]].map((e,t)=>({name:e,group:0,location:t+1,type:`storage`}))]},bindings:{settings:g,positions:d(`positions`),metadata:d(`bodies`),attributes:d(`object-attributes`),manifolds:d(`manifolds`),targets:d(`targets`),...r?{history:r}:{},...f?{vehicle:f}:{}}})}catch(e){for(let e of h)e.destroy();throw g.destroy(),_?.kernel.destroy(),e}return{byteLength:h.reduce((e,t)=>e+t.byteLength,g.byteLength),reset(e,n){let r=new ArrayBuffer(32);new Uint32Array(r).set([e*a,e*o]),new Float32Array(r).set(n,4),g.write(new Uint8Array(r));let i=t.createCommandEncoder();for(let[t,n]of m.entries())i.copyBufferToBuffer({sourceBuffer:h[t],destinationBuffer:d(n.name),destinationOffset:n.offset+e*(n.stride??n.size),size:n.size});let l=i.beginComputePass(),f=Math.ceil(Math.max(u??s,o,a,c)/64);_.kernel.dispatch(l,{bindings:_.bindings,x:Math.min(65535,f),y:Math.ceil(f/65535)}),l.end(),t.submit(i.finish())},destroy(){_.kernel.destroy(),g.destroy();for(let e of h)e.destroy()}}}function at(e,t){return`${e}x${t}`}function ot(e){let t=new Set,n=0;for(let{width:r,height:i,pages:a}of e){let e=at(r,i);if(!Number.isSafeInteger(a)||a<1||t.has(e))throw Error(`Invalid terrain atlas pools`);t.add(e),n+=Ve(r,i)*a*4}if(!n||n>2**28)throw Error(`Terrain atlas exceeds address capacity`);return n}function st(e,t){if(e===t)return!0;let n=new Uint32Array(e.buffer,e.byteOffset,e.length),r=new Uint32Array(t.buffer,t.byteOffset,t.length);return n.length===r.length&&n.every((e,t)=>e===r[t])}function ct(e){let t=new Uint32Array(e.buffer,e.byteOffset,e.length),n=2166136261;for(let e of t)n=Math.imul(n^e,16777619);return n>>>0}var lt=class{pools=new Map;slotPools=new Map;leases=new Map;livePages=new Map;wordLength;capacity;privateSlotBytes;constructor(e,t){this.wordLength=ot(e)/4;let n=new Map;for(let{width:e,height:r}of t){let t=at(e,r);n.set(t,(n.get(t)??0)+1)}let r=0,i=0;for(let{width:t,height:a,pages:o}of e){let e=Ve(t,a),s=at(t,a);if(o>(n.get(s)??0))throw Error(`Terrain atlas pool exceeds its reserved grid slots`);this.pools.set(s,{words:e,pages:o,firstPage:r,firstWord:i,free:new Set(Array.from({length:o},(e,t)=>r+t)),byHash:new Map}),r+=o,i+=e*o}this.capacity=r;let a=0;for(let{collider:e,width:n,height:r}of t){let t=this.pools.get(at(n,r));if(!t)throw Error(`Missing terrain atlas pool for a reserved grid`);this.slotPools.set(e,t),a+=t.words*4}this.privateSlotBytes=a}bind(e){let t=new Map,n=new Map,r=new Map,i=new Set,a=new Map,o=(e,n)=>t.set(e,(t.get(e)??0)+n);for(let{collider:t,data:s}of e){let e=this.slotPools.get(t);if(!e||i.has(t)||s&&s.length!==e.words)throw Error(`Invalid terrain atlas edit`);i.add(t);let c=this.leases.get(t);if(c&&o(c,-1),!s)continue;let l=a.get(s)??ct(s);a.set(s,l);let u=Array.from(e.byHash.get(l)??[]).find(e=>st(e.data,s));if(u){r.set(t,u),o(u,1);continue}let d=n.get(e);d||(d=new Map,n.set(e,d));let f=d.get(l);f||(f=[],d.set(l,f));let p=f.find(e=>st(e.data,s));p||(p={hash:l,data:s,references:0},f.push(p)),p.references++,r.set(t,p)}let s=new Map;for(let[e,n]of t){if(e.references+n!==0)continue;let t=s.get(e.pool);t||(t=[],s.set(e.pool,t)),t.push(e)}let c=[];for(let[e,t]of n){let n=e.free.values(),r=s.get(e)?.values();for(let i of t.values())for(let t of i){let i=n.next().value??r?.next().value?.index;if(i===void 0)throw Error(`Terrain atlas page capacity exhausted`);t.page={index:i,pool:e,hash:t.hash,data:t.data,references:t.references},c.push(t.page)}}for(let[e,n]of t)e.references+=n;for(let e of s.values())for(let t of e){let e=t.pool.byHash.get(t.hash);e.delete(t),e.size||t.pool.byHash.delete(t.hash),t.pool.free.add(t.index),this.livePages.delete(t.index)}for(let e of c)this.install(e);for(let e of i)this.leases.delete(e);let l=new Map;for(let[e,t]of r){let n=`index`in t?t:t.page;this.leases.set(e,n),l.set(e,this.getPageWord(n.pool,n.index))}return{wordsByCollider:l,uploads:c.map(e=>({word:this.getPageWord(e.pool,e.index),data:e.data}))}}getLeases(){return Array.from(this.leases,([e,t])=>[e,t.index])}snapshot(){return{leases:this.getLeases(),payloads:new Map(Array.from(this.livePages,([e,t])=>[e,t.data]))}}restore(e,t,n){let r=new Map,i=new Map;for(let[a,o]of e){let e=this.slotPools.get(a);if(!e||!Number.isInteger(o)||o<e.firstPage||o>=e.firstPage+e.pages||i.has(a))throw Error(`Invalid captured terrain atlas lease`);let s=this.getPageWord(e,o);n?.(a,s);let c=r.get(o);if(!c){let n=t(s,e.words,o);if(n.length!==e.words)throw Error(`Invalid captured terrain atlas page`);c={index:o,pool:e,data:n,hash:ct(n),references:0},r.set(o,c)}c.references++,i.set(a,c)}for(let e of this.livePages.values())e.pool.free.add(e.index);for(let e of this.pools.values())e.byHash.clear();this.livePages.clear(),this.leases.clear();for(let e of r.values())this.install(e);for(let[e,t]of i)this.leases.set(e,t)}getStats(){return{capacityPages:this.capacity,residentPages:this.livePages.size,residentSlots:this.leases.size,reservedBytes:this.wordLength*4,privateSlotBytes:this.privateSlotBytes}}getPageWord(e,t){return e.firstWord+(t-e.firstPage)*e.words}install(e){let t=e.pool.byHash.get(e.hash);t||(t=new Set,e.pool.byHash.set(e.hash,t)),t.add(e),e.pool.free.delete(e.index),this.livePages.set(e.index,e)}};function ut(e){let t=e.indices.length/3,n=Array.from({length:t},(e,t)=>t),r=e=>{for(;n[e]!==e;)n[e]=n[n[e]],e=n[e];return e},i=t=>e.positions.slice(t*3,t*3+3),a=Array(t).fill(0),o=new Map,s=ze(Array.from({length:e.positions.length/3},(e,t)=>i(t)));for(let n=0;n<t;n++){let t=e.indices.slice(n*3,n*3+3);for(let e=0;e<3;e++){let r=i(t[e]).join(`,`),a=i(t[(e+1)%3]).join(`,`),s=r<a?`${r}/${a}`:`${a}/${r}`,c=o.get(s)??[];c.push({triangle:n,side:e,opposite:t[(e+2)%3]}),o.set(s,c)}}for(let t of o.values()){if(t.length!==2)continue;let[o,c]=t,l=e.indices.slice(o.triangle*3,o.triangle*3+3);if(s(l[0],l[1],l[2],c.opposite)!==0)continue;let u=e.indices.slice(o.triangle*3,o.triangle*3+3),d=i(u[o.side]),f=i(u[(o.side+1)%3]).map((e,t)=>e-d[t]),p=e=>{let t=i(e).map((e,t)=>e-d[t]);return[f[1]*t[2]-f[2]*t[1],f[2]*t[0]-f[0]*t[2],f[0]*t[1]-f[1]*t[0]]},m=p(o.opposite),h=p(c.opposite);if(m.reduce((e,t,n)=>e+t*h[n],0)>=0)continue;a[o.triangle]|=1<<o.side,a[c.triangle]|=1<<c.side;let g=r(o.triangle),_=r(c.triangle);n[Math.max(g,_)]=Math.min(g,_)}return{features:n.map((e,t)=>r(t)+1),internalEdges:a}}function dt(e,t=!1,n,r=!1){let i=[],a=new Map,o=new Map,s=new Map,c=new Map,l=new Map;return{shapes:e.map(({shape:e},u)=>{let d=[0,0],f=[0,0,0,0],p;if(e.type===`sphere`)p=[e.radius,0,0,0];else if(e.type===`plane`)p=[(e.sizeX??0)/2,(e.sizeZ??0)/2,+!!e.doubleSided,6];else if(e.type===`box`)p=[...e.halfExtents,1];else if(e.type===`capsule`||e.type===`cylinder`)p=[e.radiusBottom,e.radiusTop,e.height,e.type===`capsule`?4:5];else if(e.type===`height-field`){let a=!t||n?.has(u),m=a?void 0:o.get(e.field);if(m)f.splice(0,f.length,...m.padding),d.splice(0,d.length,...m.policies),p=[...m.extent,3];else{let n=l.get(e.field)??He(e.field);if(t&&a&&l.set(e.field,n),r&&a)return f[1]=-e.field.width,p=[...n.extent,3],n.nodeCount&&c.set(u,n),{dimensions:p,policies:d,padding:f};let m=i.length/4;f[0]=m,f[1]=-e.field.width,f[3]=n.triangleCount,d[0]=m+n.nodeOffset,d[1]=n.nodeCount,p=[...n.extent,3];for(let e of n.data)i.push(e);a?s.set(u,m):o.set(e.field,{padding:f,policies:d,extent:n.extent})}}else{let t=e.geometry,n=a.get(t);if(n)f.splice(0,f.length,...n.padding),d.splice(0,d.length,...n.policies);else{f[0]=i.length/4,f[1]=t.positions.length/3;for(let e=0;e<t.positions.length;e+=3)i.push(t.positions[e],t.positions[e+1],t.positions[e+2],0);f[2]=i.length/4,f[3]=t.indices.length/3;let{features:e,internalEdges:n}=ut(t);for(let r=0;r<t.indices.length;r+=3)i.push(t.indices[r],t.indices[r+1],t.indices[r+2],e[r/3]*8+n[r/3]);d[0]=i.length/4,d[1]=t.nodes.length/12;for(let e of t.nodes)i.push(e);a.set(t,{padding:[...f],policies:[...d]})}p=[...t.minimum.map((e,n)=>Math.max(Math.abs(e),Math.abs(t.maximum[n]))),e.type===`convex-hull`?2:3]}return{dimensions:p,policies:d,padding:f}}),geometry:i,filters:e.map(e=>{let t=[...new Set(e.excludedColliders??[])].sort((e,t)=>e-t),n=i.length;for(let e of t)i.push(e);for(;i.length%4;)i.push(0);return[n,t.length]}),heightFields:s,atlasFields:c}}function Y(e,t){let n=new m().fromQuaternion(e).transformAsVector(t);return[n[0],n[1],n[2]]}function X(e=[0,0,0,1]){let t=Math.hypot(...e);if(!e.every(Number.isFinite)||t===0)throw Error(`Invalid body rotation`);return[e[0]/t,e[1]/t,e[2]/t,e[3]/t]}function ft(e,t,n){let r=t.map(({shape:e})=>Xe(e)),i=r.map((e,n)=>t[n].isTrigger?0:e.volume),a=i.reduce((e,t)=>e+t,0),o=Array(9).fill(0);for(let[s,c]of t.entries()){let t=a>0?e*i[s]/a:0,l=i[s]>0?t/i[s]:0,u=new m().fromQuaternion(X(c.orientation)),d=Y(X(c.orientation),r[s].center),f=(c.position??[0,0,0]).map((e,t)=>e+d[t]-n[t]);for(let e=0;e<3;e++)for(let n=0;n<3;n++){for(let t=0;t<3;t++)for(let i=0;i<3;i++)o[e*3+n]+=u[t*4+e]*r[s].tensor[t*3+i]*l*u[i*4+n];o[e*3+n]+=t*((e===n?f.reduce((e,t)=>e+t**2,0):0)-f[e]*f[n])}}let s=[1,0,0,0,1,0,0,0,1];for(let e=0;e<24;e++){let e=0,t=1;for(let[n,r]of[[0,2],[1,2]])Math.abs(o[n*3+r])>Math.abs(o[e*3+t])&&(e=n,t=r);if(Math.abs(o[e*3+t])<=1e-12*Math.max(...o.map(Math.abs)))break;let n=.5*Math.atan2(2*o[e*3+t],o[t*3+t]-o[e*3+e]),r=Math.cos(n),i=Math.sin(n);for(let n=0;n<3;n++){let a=o[n*3+e],c=o[n*3+t];o[n*3+e]=r*a-i*c,o[n*3+t]=i*a+r*c;let l=s[e*3+n],u=s[t*3+n];s[e*3+n]=r*l-i*u,s[t*3+n]=i*l+r*u}for(let n=0;n<3;n++){let a=o[e*3+n],s=o[t*3+n];o[e*3+n]=r*a-i*s,o[t*3+n]=i*a+r*s}}let c=new Le().fromMatrix3(s).normalize();return{diagonal:[o[0],o[4],o[8]],orientation:[c[0],c[1],c[2],c[3]]}}function pt(e){return{pairCount:e[0],droppedPairs:e[1],invalidBounds:e[2],candidateTests:e[3],occupiedLevelMask:e[4],oversizedBounds:e[5],incompleteQueries:e[6]}}var mt=class{id;props;constructor(e){if(this.id=e.id??`rigid-body-broad-phase`,this.props=e,A(e.minima,[`float32x3`],`broad-phase minima`),A(e.maxima,[`float32x3`],`broad-phase maxima`),A(e.pairs,[`uint32x2`],`broad-phase pairs`),A(e.diagnostics,[`uint32`],`broad-phase diagnostics`),e.objectMetadata&&A(e.objectMetadata,[`uint32`],`broad-phase object metadata`),e.activeInstances&&(A(e.activeInstances,[`uint32`],`active instances`),!e.partitionSize||e.activeInstances.length!==16+9*e.minima.length/e.partitionSize))throw Error(`Invalid active instance queue`);let t=e.minima.length;if(e.bucketState&&(A(e.bucketState,[`uint32`],`persistent buckets`),!e.activeInstances||e.bucketState.buffer.transient||e.bucketState.length!==2**Math.ceil(Math.log2(Math.max(1,t*2)))+t+2))throw Error(`Invalid persistent bucket storage`);let n=e.maximumCandidateTestsPerQuery??4096,r=e.minimumCellSize??1/1024;if(e.partitionSize!==void 0&&(!Number.isSafeInteger(e.partitionSize)||e.partitionSize<1||t%e.partitionSize!==0)||t!==e.maxima.length||e.objectMetadata&&e.objectMetadata.length!==t||t>65535||e.diagnostics.length<8||!Number.isFinite(r)||r<=0||!Number.isSafeInteger(n)||n<1||n>65535)throw Error(`Invalid rigid-body broad-phase layout`);let i=[e.pairs,e.diagnostics,...e.bucketState?[e.bucketState]:[]];for(let t of i)for(let n of[e.minima,e.maxima,...e.objectMetadata?[e.objectMetadata]:[],...e.activeInstances?[e.activeInstances]:[],...i.filter(e=>e!==t)])if(t.buffer===n.buffer){let e=D(t),r=D(n);if(T(t,n)||e.offset<r.offset+r.size&&r.offset<e.offset+e.size)throw Error(`Broad-phase storage bindings overlap`)}}getCommandNodes(e){let{minima:t,maxima:n,pairs:i,diagnostics:a}=this.props,s=t.length,c=w(e,`${this.id}-keys`,`uint32`,s),l=w(e,`${this.id}-values`,`uint32`,s),u=w(e,`${this.id}-sorted-keys`,`uint32`,s),d=w(e,`${this.id}-sorted-values`,`uint32`,s),f=w(e,`${this.id}-levels`,`uint32`,s*(this.props.activeInstances?2:1)),p={minima:t,maxima:n,keys:c,values:l,sortedKeys:u,sortedValues:d,levels:f,oversized:this.props.activeInstances?e.createDataView(f.buffer,{format:`uint32`,length:s,byteOffset:s*4}):w(e,`${this.id}-oversized`,`uint32`,s),pairs:i,diagnostics:a,objectMetadata:this.props.objectMetadata??l,...this.props.activeInstances?{activeInstances:this.props.activeInstances,heads:this.props.bucketState??w(e,`${this.id}-heads`,`uint32`,2**Math.ceil(Math.log2(Math.max(1,s*2)))+s+2)}:{}},m=Object.keys(p),h=ht(this.props,p),g={clear:`Reset broad-phase diagnostics and candidate counts.`,assign:`Assign collider bounds to hierarchical spatial grid cells.`,discover:`Discover potentially overlapping collider pairs from the sorted grid.`},_=(t,n,i,a)=>{n=n.filter(e=>!this.props.activeInstances||![`keys`,`oversized`].includes(e));let s=n.map(e=>({name:e,group:0,location:m.indexOf(e),type:[`keys`,`values`,`levels`,`oversized`,`pairs`,`diagnostics`,`heads`].includes(e)?`storage`:`read-only-storage`})),c=()=>{let r=new o(e.device,{id:`${this.id}-${t}`,source:h,entryPoint:t,shaderLayout:{bindings:s}});return{encode:({computePass:e,getBuffer:i})=>{let o={};for(let e of n)o[e]=O(p[e],i);this.props.activeInstances&&[`assign`,`discover`].includes(t)?r.dispatchIndirect(e,{bindings:o,indirectBuffer:i(this.props.activeInstances.buffer),indirectOffset:D(this.props.activeInstances).offset+32}):r.dispatch(e,{bindings:o,x:a,y:1,z:1})},destroy:()=>r.destroy()}};return r({id:`${this.id}-${t}`,description:g[t],workload:{commandCount:1},resources:[...this.props.activeInstances&&[`assign`,`discover`].includes(t)?[{buffer:this.props.activeInstances,usage:`indirect`}]:[],...n.map(e=>({buffer:p[e],usage:i.includes(e)?`storage-read-write`:`storage-read`}))],compile:c})};return[_(`clear`,[`diagnostics`],[`diagnostics`],1),...this.props.activeInstances?[_(`clearBuckets`,[`heads`],[`heads`],1)]:[],_(`assign`,[`minima`,`maxima`,`keys`,`values`,`levels`,`oversized`,`diagnostics`,...this.props.objectMetadata?[`objectMetadata`]:[],...this.props.activeInstances?[`heads`,`activeInstances`]:[]],[`keys`,`values`,`levels`,`oversized`,`diagnostics`,...this.props.activeInstances?[`heads`]:[]],Math.max(1,Math.ceil(s/64))),...this.props.activeInstances?[]:new C({id:`${this.id}-sort`,keys:c,values:l,outputKeys:u,outputValues:d}).getCommandNodes(e),_(`discover`,[`minima`,`maxima`,...this.props.activeInstances?[]:[`sortedKeys`,`sortedValues`],`levels`,`oversized`,`pairs`,`diagnostics`,...this.props.activeInstances?[`heads`,`keys`,`values`,`activeInstances`]:[]],[`pairs`,`diagnostics`],Math.max(1,Math.ceil(s/64)))]}};function ht(e,t){let n=Object.keys(t),r=Object.fromEntries(n.map(e=>[e,E(t[e])])),i=new Set([`keys`,`values`,`levels`,`oversized`,`pairs`,`diagnostics`,`heads`]),a=`
${n.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${i.has(e)?`read_write`:`read`}> ${e}:array<${e===`minima`||e===`maxima`?`f32`:[`diagnostics`,`heads`].includes(e)?`atomic<u32>`:`u32`}>;`).join(`
`)}
const BODY_COUNT:u32=${e.minima.length}u;
const PAIR_CAPACITY:u32=${e.pairs.length}u;
const BASE_CELL:f32=${e.minimumCellSize??1/1024};
const MAXIMUM_CANDIDATES:u32=${e.maximumCandidateTestsPerQuery??4096}u;
fn minimum(index:u32)->vec3f{let offset=${r.minima}u+index*3u;return vec3f(minima[offset],minima[offset+1u],minima[offset+2u]);}
fn maximum(index:u32)->vec3f{let offset=${r.maxima}u+index*3u;return vec3f(maxima[offset],maxima[offset+1u],maxima[offset+2u]);}
fn valid(index:u32)->bool{let lower=minimum(index);let upper=maximum(index);return all(lower<=upper)&&all(abs(lower)<=vec3f(3.4028234663852886e38))&&all(abs(upper)<=vec3f(3.4028234663852886e38));}
fn center(index:u32)->vec3f{return minimum(index)*0.5+maximum(index)*0.5;}
fn cell(index:u32,level:u32)->vec3i{return vec3i(floor(center(index)/(BASE_CELL*exp2(f32(level)))));}
fn domain(index:u32)->u32{return ${e.partitionSize?`index/${e.partitionSize}u`:`0u`};}
fn hash(coordinate:vec3i,level:u32,domainIndex:u32)->u32{
 let words=bitcast<vec3u>(coordinate);var result=(words.x*73856093u)^(words.y*19349663u)^(words.z*83492791u)^(level*2654435761u)^(domainIndex*1597334677u);
 result=(result^(result>>16u))*2246822519u;return result^(result>>13u);
}
@compute @workgroup_size(8) fn clear(@builtin(local_invocation_index) index:u32){atomicStore(&diagnostics[${r.diagnostics}u+index],0u);}
@compute @workgroup_size(64) fn assign(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x;if(index>=BODY_COUNT){return;}
 values[${r.values}u+index]=index;
 if(!valid(index)){keys[${r.keys}u+index]=0xffffffffu;levels[${r.levels}u+index]=33u;atomicAdd(&diagnostics[${r.diagnostics}u+2u],1u);return;}
 let extent=maximum(index)-minimum(index);let size=max(extent.x,max(extent.y,extent.z));
 let required=ceil(log2(max(size*2.0/BASE_CELL,1.0)));
 var level=u32(clamp(required,0.0,32.0));
 // Very remote tiny objects cannot be represented by signed integer cell coordinates.
 if(level<32u&&any(abs(center(index)/(BASE_CELL*exp2(f32(level))))>vec3f(1048576.0))){level=32u;}
 levels[${r.levels}u+index]=level|(${e.objectMetadata?`(objectMetadata[${r.objectMetadata}u+index]&0x1ffffu)`:`(index|(1u<<16u))`}<<6u);
 if(level>=32u){let slot=atomicAdd(&diagnostics[${r.diagnostics}u+5u],1u);oversized[${r.oversized}u+slot]=index;keys[${r.keys}u+index]=0xffffffffu;return;}
 atomicOr(&diagnostics[${r.diagnostics}u+4u],1u<<level);keys[${r.keys}u+index]=hash(cell(index,level),level,domain(index));
}
fn lowerBound(key:u32)->u32{var lower=0u;var upper=BODY_COUNT;loop{if(lower>=upper){break;}let middle=(lower+upper)/2u;if(sortedKeys[${r.sortedKeys}u+middle]<key){lower=middle+1u;}else{upper=middle;}}return lower;}
fn emit(first:u32,second:u32){
 if(domain(first)!=domain(second)){return;}
 let firstMetadata=levels[${r.levels}u+first]>>6u;let secondMetadata=levels[${r.levels}u+second]>>6u;
 if((firstMetadata&0xffffu)==(secondMetadata&0xffffu)||((firstMetadata|secondMetadata)&0x10000u)==0u){return;}
 if(any(maximum(first)<minimum(second))||any(maximum(second)<minimum(first))){return;}
 let slot=atomicAdd(&diagnostics[${r.diagnostics}u],1u);
 if(slot>=PAIR_CAPACITY){atomicAdd(&diagnostics[${r.diagnostics}u+1u],1u);return;}
 pairs[${r.pairs}u+slot*2u]=min(first,second);pairs[${r.pairs}u+slot*2u+1u]=max(first,second);
}
@compute @workgroup_size(64) fn discover(@builtin(global_invocation_id) invocation:vec3u){
 let first=invocation.x;if(first>=BODY_COUNT){return;}let ownLevel=levels[${r.levels}u+first]&63u;if(ownLevel==33u){return;}
 var tested=0u;var occupied=0u;if(ownLevel<32u){occupied=atomicLoad(&diagnostics[${r.diagnostics}u+4u])&(0xffffffffu<<ownLevel);}
 loop{if(occupied==0u){break;}let level=firstTrailingBit(occupied);occupied&=~(1u<<level);let origin=cell(first,level);
  for(var z=-1;z<=1;z++){for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
   let coordinate=origin+vec3i(x,y,z);let key=hash(coordinate,level,domain(first));var cursor=lowerBound(key);
   loop{if(cursor>=BODY_COUNT||sortedKeys[${r.sortedKeys}u+cursor]!=key){break;}let second=sortedValues[${r.sortedValues}u+cursor];cursor++;
    if(tested>=MAXIMUM_CANDIDATES){atomicAdd(&diagnostics[${r.diagnostics}u+6u],1u);return;}tested++;atomicAdd(&diagnostics[${r.diagnostics}u+3u],1u);
    if((levels[${r.levels}u+second]&63u)!=level||(level==ownLevel&&second<=first)){continue;}
    if(domain(first)!=domain(second)||any(cell(second,level)!=coordinate)){continue;}
    emit(first,second);
   }
  }}}
 }
 let oversizedCount=atomicLoad(&diagnostics[${r.diagnostics}u+5u]);
 for(var index=0u;index<oversizedCount;index++){let second=oversized[${r.oversized}u+index];if(domain(first)!=domain(second)||second==first||(ownLevel==32u&&second<first)){continue;}
  if(tested>=MAXIMUM_CANDIDATES){atomicAdd(&diagnostics[${r.diagnostics}u+6u],1u);return;}tested++;atomicAdd(&diagnostics[${r.diagnostics}u+3u],1u);emit(first,second);
 }
}
`;if(e.activeInstances){let t=e.minima.length/e.partitionSize,n=r.activeInstances+16+t*8,i=2**Math.ceil(Math.log2(Math.max(1,e.minima.length*2))),o=i-1;a+=`
fn activeCount()->u32{return activeInstances[${r.activeInstances}u]*${e.partitionSize}u;}
fn activeObject(index:u32)->u32{return activeInstances[${n}u+index/${e.partitionSize}u]*${e.partitionSize}u+index%${e.partitionSize}u;}
@compute @workgroup_size(64) fn clearBuckets(@builtin(global_invocation_id) invocation:vec3u){
 // First use initializes the table; subsequent steps clear only buckets touched last step.
 let initialized=${e.bucketState?`atomicLoad(&heads[${r.heads}u+${i+1}u])`:`0u`};
 let count=select(${i}u,atomicLoad(&heads[${r.heads}u+${i}u]),initialized!=0u);
 for(var index=invocation.x;index<count;index+=64u){
  var bucket=index;if(initialized!=0u){bucket=atomicLoad(&heads[${r.heads}u+${i+2}u+index]);}
  atomicStore(&heads[${r.heads}u+bucket],0xffffffffu);
 }
 storageBarrier();
 if(invocation.x==0u){atomicStore(&heads[${r.heads}u+${i}u],0u);atomicStore(&heads[${r.heads}u+${i+1}u],1u);}
}
`,a=a.replace(`var tested=0u;`,`var tested=0u;var bucketVisits=0u;`).replace(`let index=invocation.x;if(index>=BODY_COUNT){return;}`,`let work=invocation.x;if(work>=activeCount()){return;}let index=activeObject(work);`).replace(`let first=invocation.x;if(first>=BODY_COUNT){return;}`,`let work=invocation.x;if(work>=activeCount()){return;}let first=activeObject(work);`).replace(`keys[`+r.keys+`u+index]=hash(cell(index,level),level,domain(index));`,`let key=hash(cell(index,level),level,domain(index));let bucket=key&${o}u;let previous=atomicExchange(&heads[${r.heads}u+bucket],index);values[${r.values}u+index]=previous;
 if(previous==0xffffffffu){let touched=atomicAdd(&heads[${r.heads}u+${i}u],1u);atomicStore(&heads[${r.heads}u+${i+2}u+touched],bucket);}`).replace(`var cursor=lowerBound(key);`,`var cursor=atomicLoad(&heads[${r.heads}u+(key&${o}u)]);`).replace(`if(cursor>=BODY_COUNT||sortedKeys[${r.sortedKeys}u+cursor]!=key){break;}let second=sortedValues[${r.sortedValues}u+cursor];cursor++;`,`if(cursor>=BODY_COUNT){break;}if(bucketVisits>=${Math.min(4294967295,(e.maximumCandidateTestsPerQuery??4096)*32)}u){atomicAdd(&diagnostics[${r.diagnostics}u+6u],1u);return;}bucketVisits++;let second=cursor;cursor=values[${r.values}u+second];if(domain(first)!=domain(second)||(levels[${r.levels}u+second]&63u)!=level||any(cell(second,level)!=coordinate)){continue;}`),a=a.replace(/keys\[[^\]]+\]=0xffffffffu;/g,``).replace(/oversized\[/g,`levels[`)}return a}function gt(e){return{steps:e[0],incompleteSteps:e[1],droppedPairs:e[2],droppedManifolds:e[3],incompleteQueries:e[4],invalidBounds:e[5],droppedTriangleQueries:e[6],unresolvedQueries:e[7],incompleteIslandUnions:e[8],incompleteMeshQueries:e[11],incompleteContinuousBodies:e[12],incompleteTriggerQueries:e[13],invalidBodyStates:e[14],maximumCandidatePairs:e[9],maximumCandidateTests:e[10],saturated:e[15]!==0,complete:e[1]===0&&e[15]===0}}function _t(t,n,r,i){let a=[...i.broadPhase?[{name:`discovery`,...i.broadPhase}]:[],...i.targets?[{name:`cache`,...i.targets}]:[],...i.meshTasks?[{name:`mesh`,...i.meshTasks}]:[],...i.parallelState?[{name:`islands`,...i.parallelState}]:[],...i.continuous?[{name:`continuous`,...i.continuous}]:[],...i.triggers?[{name:`triggers`,...i.triggers}]:[],...i.validity?[{name:`validity`,...i.validity}]:[]],o=[{name:`statistics`,buffer:r,resource:i.statisticsResource??t.importBuffer({id:n,byteLength:r.byteLength,usage:e.STORAGE},r)},...a],s={id:n,source:`
${o.map(({name:e},t)=>`@group(0) @binding(${t}) var<storage,${t===0?`read_write`:`read`}> ${e}:array<u32>;`).join(`
`)}
fn accumulate(index:u32,value:u32){
 let previous=statistics[index];
 if(value>0xffffffffu-previous){statistics[index]=0xffffffffu;statistics[15]=1u;}
 else {statistics[index]=previous+value;}
}
@compute @workgroup_size(1) fn record(){
 var failures:array<u32,7>;
 ${i.broadPhase?`failures[0]=discovery[${i.broadPhase.wordOffset+1}u];failures[2]=discovery[${i.broadPhase.wordOffset+6}u];failures[3]=discovery[${i.broadPhase.wordOffset+2}u];statistics[9]=max(statistics[9],discovery[${i.broadPhase.wordOffset}u]);statistics[10]=max(statistics[10],discovery[${i.broadPhase.wordOffset+3}u]);`:``}
 ${i.targets?`failures[1]=cache[${i.targets.wordOffset}u];`:``}
 ${i.meshTasks?`failures[4]=mesh[1];failures[5]=mesh[2];`:``}
 ${i.parallelState?`failures[6]=islands[0];`:``}
 var incomplete=false;
 for(var index=0u;index<7u;index++){accumulate(index+2u,failures[index]);incomplete=incomplete||failures[index]>0u;}
 ${i.meshTasks?`accumulate(11u,mesh[3]);incomplete=incomplete||mesh[3]>0u;`:``}
 ${i.continuous?`for(var body=0u;body<${i.continuous.count}u;body++){let failure=continuous[body*4u];accumulate(12u,failure);incomplete=incomplete||failure!=0u;}`:``}
 ${i.triggers?`for(var group=0u;group<${i.triggers.count}u;group++){let failure=select(0u,1u,(triggers[group*4u]&4u)!=0u);accumulate(13u,failure);incomplete=incomplete||failure!=0u;}`:``}
 ${i.validity?`for(var body=0u;body<${i.validity.count}u;body++){accumulate(14u,validity[body]);incomplete=incomplete||validity[body]!=0u;}`:``}
 accumulate(0u,1u);if(incomplete){accumulate(1u,1u);}
}`,entryPoint:`record`,shaderLayout:{bindings:o.map(({name:e},t)=>({name:e,location:t,group:0,type:t===0?`storage`:`read-only-storage`}))},bindings:Object.fromEntries(o.map(({name:e,buffer:t})=>[e,t]))},c=e=>({encode:({computePass:t})=>e.kernel.dispatch(t,{bindings:e.bindings,x:1}),destroy:()=>e.kernel.destroy()});t.addComputePass({id:n,workload:{commandCount:1},description:`Summarize contacts, solver limits, and simulation failures for diagnostics.`,resources:o.map(({resource:e},t)=>({buffer:e,usage:t===0?`storage-read-write`:`storage-read`})),compile:({device:e})=>c(K(e,s)),compileAsync:async({device:e})=>c(await q(e,s))})}function vt(e,t,n,r=0){let i=new ArrayBuffer(e.length*48),a=new Float32Array(i),o=new Uint32Array(i);for(let[i,s]of e.entries()){let{origin:e,direction:c,maximumDistance:l,radius:u,excludeBody:d}=s,f=Math.hypot(...c);if(`colliderIndices`in s||e.length!==3||!e.every(e=>Number.isFinite(Math.fround(e)))||c.length!==3||!Number.isFinite(f)||f===0||!Number.isFinite(Math.fround(l))||l<0||u!==void 0&&(!Number.isFinite(Math.fround(u))||u<0)||d!==void 0&&(!Number.isInteger(d)||d<0||d>=t))throw Error(`Invalid batched collision cast`);let p=i*48/4;a.set([...e,u??0,...c.map(e=>e/f),l],p),o.set([u===void 0?0:2,r,d??4294967295,n],p+8)}return new Uint8Array(i)}function yt(e,t,n){return{body:e[n],collider:e[n+1],point:[t[n+4],t[n+5],t[n+6]],distance:t[n+7],normal:[t[n+8],t[n+9],t[n+10]]}}function bt(e){let t=new Uint32Array(e.buffer,e.byteOffset,e.byteLength/4),n=new Float32Array(e.buffer,e.byteOffset,e.byteLength/4);return Array.from({length:e.byteLength/64},(e,r)=>{let i=r*64/4;return{hits:t[i]?[yt(t,n,i+4)]:[],totalHits:t[i+1],truncated:!1,complete:t[i+2]===0}})}var xt=`
struct Query { origin:vec4f, direction:vec4f, settings:vec4u }
struct QueryHit { identifiers:vec4u, point:vec4f, normal:vec4f }
struct QueryOutput { count:u32, total:u32, reserved:vec2u, hits:array<QueryHit> }
@group(0) @binding(12) var<uniform> query:Query;
@group(0) @binding(13) var<storage,read> querySelection:array<u32>;
@group(0) @binding(14) var<storage,read_write> queryOutput:QueryOutput;
fn queryCollider(collider:u32,request:Query)->QueryHit {
  let shape=bodies.colliders[collider].shape;
  let origin=colliderLocal(collider,request.origin.xyz-colliderPosition(collider));
  let direction=colliderLocal(collider,request.direction.xyz);
  var point=origin;var normal=vec3f(0);var distance=0.0;var hit=false;
  var complete=1u;
  if(request.settings.x==2u||shape.w>1.0){
   if(request.settings.x==1u){let surface=closestSurface(collider,origin);hit=surface.distance<=request.origin.w;point=surface.point;normal=select(vec3f(0),(origin-point)/max(length(origin-point),1e-20),surface.distance>0.0);complete=surface.complete;if(shape.w==6.0&&shape.z==0.0&&origin.y<0.0){hit=false;}}
   else{let sweep=sweepSphere(collider,origin,direction,request.direction.w,request.origin.w,false);hit=sweep.hit!=0u;point=sweep.point;normal=sweep.normal;distance=sweep.distance;complete=sweep.complete;}
  }else if(request.settings.x==1u){
   if(shape.w==0.0){let lengthFromCenter=length(origin);hit=lengthFromCenter<=shape.x+request.origin.w;normal=select(vec3f(1,0,0),origin/max(lengthFromCenter,1e-20),lengthFromCenter>1e-20);point=normal*shape.x;}
   else {point=clamp(origin,-shape.xyz,shape.xyz);let separation=origin-point;let lengthFromSurface=length(separation);hit=lengthFromSurface<=request.origin.w;normal=separation/max(lengthFromSurface,1e-20);}
  }else if(shape.w==0.0){
   let projection=dot(origin,direction);
   // Avoid cancellation between large squared distances for distant rays.
   let perpendicular=origin-direction*projection;let discriminant=shape.x*shape.x-dot(perpendicular,perpendicular);
   if(dot(origin,origin)<=shape.x*shape.x){hit=true;}
   else if(discriminant>=0.0){distance=-projection-sqrt(discriminant);hit=distance>=0.0;point=origin+direction*distance;normal=normalize(point);}
  }else{
   var enter=0.0;var leave=request.direction.w;hit=true;
   for(var coordinate=0u;coordinate<3u;coordinate++){
    if(direction[coordinate]==0.0){if(abs(origin[coordinate])>shape[coordinate]){hit=false;}}
    else{
     let first=(-shape[coordinate]-origin[coordinate])/direction[coordinate];let second=(shape[coordinate]-origin[coordinate])/direction[coordinate];
     let lower=min(first,second);let upper=max(first,second);
     if(lower>enter){enter=lower;normal=vec3f(0);normal[coordinate]=select(1.0,-1.0,direction[coordinate]>0.0);}
     leave=min(leave,upper);
    }
   }
   distance=enter;point=origin+direction*distance;hit=hit&&enter<=leave&&leave>=0.0;
  }
  return QueryHit(vec4u(colliderBody(collider),collider,select(0u,1u,hit&&distance<=request.direction.w),complete),vec4f(colliderPosition(collider)+rotate(colliderRotation(collider),point),distance),vec4f(rotate(colliderRotation(collider),normal),0));
}
@compute @workgroup_size(64) fn queryColliders(@builtin(global_invocation_id) invocation:vec3u){
 let collider=invocation.x;if(collider>=COLLIDER_COUNT){return;}
 queryOutput.hits[collider]=QueryHit();
 if(querySelection[collider]!=0u){queryOutput.hits[collider]=queryCollider(collider,query);}
}
@compute @workgroup_size(1) fn reduceQueries(){
 queryOutput.count=0u;queryOutput.total=0u;queryOutput.reserved=vec2u(0);var nearest=query.direction.w;
 for(var collider=0u;collider<COLLIDER_COUNT;collider++){
  if(querySelection[collider]==0u){continue;}
  let candidate=queryOutput.hits[collider];if(candidate.identifiers.w==0u){queryOutput.reserved.x++;}
  if(candidate.identifiers.z==0u){continue;}queryOutput.total++;
  var slot=queryOutput.count;
  if(query.settings.x!=1u){if(candidate.point.w>nearest){continue;}if(queryOutput.count>0u&&candidate.point.w==nearest){continue;}nearest=candidate.point.w;slot=0u;}
  if(slot>=query.settings.y){continue;}queryOutput.hits[slot]=candidate;queryOutput.count=max(queryOutput.count,slot+1u);
 }
}
`;function St(e=0){return`
struct BatchResult {header:vec4u,hit:QueryHit}
@group(0) @binding(30) var<storage,read> batchCommands:array<Query>;
@group(0) @binding(31) var<storage,read_write> batchResults:array<BatchResult>;
var<workgroup> reducedHits:array<QueryHit,64>;
var<workgroup> reducedCounts:array<vec2u,64>;

// Match the scalar reducer: prefer the smaller collider index at equal distance.
fn closer(first:QueryHit,second:QueryHit)->bool{
 return first.identifiers.z!=0u&&(second.identifiers.z==0u||
   first.point.w<second.point.w||
   (first.point.w==second.point.w&&first.identifiers.y<second.identifiers.y));
}
${e?Ct(e):``}
fn accumulateCast(
 collider:u32,command:Query,best:ptr<function,QueryHit>,counts:ptr<function,vec2u>
){
 if(colliderBody(collider)==command.settings.z){return;}
 let candidate=queryCollider(collider,command);
 (*counts)+=vec2u(candidate.identifiers.z,select(0u,1u,candidate.identifiers.w==0u));
 if(closer(candidate,*best)){*best=candidate;}
}
@compute @workgroup_size(64) fn castBatch(
 @builtin(workgroup_id) groupIndex:vec3u,
 @builtin(local_invocation_index) lane:u32
){
 let command=batchCommands[groupIndex.x];
 var best=QueryHit();var counts=vec2u(0);
 ${e?`traverseCastBounds(lane,command,&best,&counts);`:``}
 for(var work=lane+command.settings.y;work<command.settings.w;work+=64u){
  accumulateCast(querySelection[work],command,&best,&counts);
 }
 reducedHits[lane]=best;reducedCounts[lane]=counts;workgroupBarrier();
 for(var stride=32u;stride>0u;stride/=2u){
  if(lane<stride){
   let neighbor=lane+stride;
   if(closer(reducedHits[neighbor],reducedHits[lane])){reducedHits[lane]=reducedHits[neighbor];}
   reducedCounts[lane]+=reducedCounts[neighbor];
  }
  workgroupBarrier();
 }
 if(lane==0u){
  let hit=reducedHits[0];let counts=reducedCounts[0];
  batchResults[groupIndex.x]=BatchResult(vec4u(hit.identifiers.z,counts.x,counts.y,0u),hit);
 }
}
`}function Ct(e){return`
@group(0) @binding(26) var<storage,read> nodeMinima:array<f32>;
@group(0) @binding(27) var<storage,read> nodeMaxima:array<f32>;
const CAST_LEAVES:u32=${e}u;
const CAST_SUBTREES:u32=min(CAST_LEAVES,8u);

fn traverseCastBounds(
 lane:u32,command:Query,best:ptr<function,QueryHit>,counts:ptr<function,vec2u>
){
 if(lane>=CAST_SUBTREES){return;}
 // One-based heap addresses make sibling and parent navigation arithmetic.
 let root=CAST_SUBTREES+lane;
 var node=root;
 // The world slab and local intersection use different arithmetic orders.
 let directionRoundoff=command.direction.w*vec3f(2e-6);
 let padding=command.origin.w*1.000002+abs(command.origin.xyz)*2e-6+directionRoundoff;
 loop{
  let offset=(node-1u)*3u;
  let lower=vec3f(nodeMinima[offset],nodeMinima[offset+1u],nodeMinima[offset+2u]);
  let upper=vec3f(nodeMaxima[offset],nodeMaxima[offset+1u],nodeMaxima[offset+2u]);
  if(all(lower<=upper)&&intersectsSweepBounds(
   command.origin.xyz,command.direction.xyz,command.direction.w,lower-padding,upper+padding
  )){
   if(node<CAST_LEAVES){node*=2u;continue;}
   let row=node-CAST_LEAVES;
   if(row<command.settings.y){accumulateCast(querySelection[row],command,best,counts);}
  }
  while(node>root&&(node&1u)!=0u){node/=2u;}
  if(node==root){break;}
  node+=1u;
 }
}
`}function wt(e,t,n,r=!1){let i=e*8+8,a=i+n*2,o=a+t,s=o+t,c=s+n,l=c+n,u=Math.ceil((l+n)/2)*2,d=u+n*2,f=d+n,p=f+t,m=p+t,h=Math.ceil((m+8)/4)*4,g=h+n*104;return{keyOffset:i,headOffset:a,frameOffset:o,linkOffset:s,markOffset:c,journalOffset:l,savedKeyOffset:u,savedLinkOffset:d,savedHeadOffset:f,savedFrameOffset:p,savedHeaderOffset:m,savedManifoldOffset:h,failureOffset:g,byteLength:(g+(r?Math.ceil((t+1)/4)*4:0))*4}}function Tt(e){if(!e.axes.length||e.axes.length>3||new Set(e.axes).size!==e.axes.length||e.axes.some(e=>!Number.isInteger(e)||e<0||e>2)||e.drive&&e.axes.length!==1)throw Error(`Invalid constraint axes`);for(let t of[e.minimum,e.maximum,e.drive?.positionTarget,e.drive?.velocityTarget])if(t!==void 0&&!Number.isFinite(Math.fround(t)))throw Error(`Invalid constraint coordinate`);for(let t of[e.stiffness,e.damping,e.drive?.stiffness,e.drive?.damping,e.drive?.maximumForce])if(t!==void 0&&(!Number.isFinite(Math.fround(t))||t<0))throw Error(`Invalid constraint response`);if((e.minimum??-1/0)>(e.maximum??1/0)||e.drive?.mode!==void 0&&![`force`,`acceleration`].includes(e.drive.mode))throw Error(`Invalid constraint bounds`)}function Et(){return`
fn generalJointDriven(index:u32)->bool{return targets.joints[index].general.control.y>0.0;}
fn generalConstraintRow(index:u32,row:u32,firstPoint:vec3f,secondPoint:vec3f,axis:vec3f,coordinate:f32,warm:bool,locked:bool){
 let joint=JOINTS[index];let constraint=targets.joints[index].general;let angular=constraint.axes.w>0.0;
 let first=joint.identifiers.x;let second=joint.identifiers.y;
 // Changing radial/conical directions invalidate scalar warm starts. Rebuild these small rows each step.
 if(warm){targets.joints[index].impulses[row]=0.0;return;}
 let inverseMass=jointMass(first,second,firstPoint,secondPoint,axis,angular);if(inverseMass<=1e-20){return;}
 let speed=jointVelocity(first,second,firstPoint,secondPoint,axis,angular);
 let previous=targets.joints[index].impulses[row];let timeStep=settings.gravity.w;
 var accumulated=0.0;
 if(constraint.control.y>0.0){
  let effectiveScale=select(1.0,1.0/inverseMass,constraint.control.z>0.0);
  let stiffness=constraint.drive.z*effectiveScale;let damping=constraint.drive.w*effectiveScale;
  // Implicit spring/damper evaluated against the velocity before this row's accumulated impulse.
  let force=stiffness*(constraint.drive.x-coordinate-timeStep*speed)+damping*(constraint.drive.y-speed);
  let increment=(timeStep*force-previous)/(1.0+timeStep*(damping+timeStep*stiffness)*inverseMass);
  let cap=constraint.control.w*timeStep;
  accumulated=clamp(previous+increment,-cap,cap);
 }else{
  let minimum=select(constraint.limits.x,0.0,locked);let maximum=select(constraint.limits.y,0.0,locked);
  if(constraint.control.x>0.0){
   let error=coordinate-clamp(coordinate,minimum,maximum);
   if(error!=0.0){
    let stiffness=constraint.limits.z;let damping=constraint.limits.w;
    let force= -stiffness*(error+timeStep*speed)-damping*speed;
    accumulated=previous+(timeStep*force-previous)/(1.0+timeStep*(damping+timeStep*stiffness)*inverseMass);
    accumulated=select(min(0.0,accumulated),max(0.0,accumulated),error<0.0);
   }
  }else{
   var minimumSpeed=(minimum-coordinate)/timeStep;var maximumSpeed=(maximum-coordinate)/timeStep;
   if(coordinate<minimum){minimumSpeed=min(settings.stability.z,settings.stability.y*(minimum-coordinate)/timeStep);}
   if(coordinate>maximum){maximumSpeed=max(-settings.stability.z,settings.stability.y*(maximum-coordinate)/timeStep);}
   accumulated=previous+(clamp(speed,minimumSpeed,maximumSpeed)-speed)/inverseMass;
   if(coordinate<minimum){accumulated=max(0.0,accumulated);}else if(coordinate>maximum){accumulated=min(0.0,accumulated);}
  }
 }
 targets.joints[index].impulses[row]=accumulated;
 jointImpulse(first,second,firstPoint,secondPoint,axis,accumulated-previous,angular);
}
fn solveGeneralJoint(index:u32,firstPoint:vec3f,secondPoint:vec3f,firstRotation:vec4f,secondRotation:vec4f,warm:bool){
 let constraint=targets.joints[index].general;let angular=constraint.axes.w>0.0;
 let count=dot(constraint.axes.xyz,vec3f(1));let offset=secondPoint-firstPoint;
 var relative=multiplyRotation(vec4f(-firstRotation.xyz,firstRotation.w),secondRotation);
 if(relative.w<0.0){relative=-relative;}
 // A hard zero-radius ball/socket or cone needs independent rows. Soft limits retain their radial metric.
 if(count>1.0&&constraint.limits.x<=0.0&&constraint.limits.y==0.0&&constraint.control.y==0.0&&constraint.control.x==0.0){
  for(var component=0u;component<3u;component++){
   if(constraint.axes[component]==0.0){continue;}var basis=vec3f(0);basis[component]=1.0;
   let axis=rotate(firstRotation,basis);
   let coordinate=select(dot(offset,axis),2.0*atan2(relative[component],relative.w),angular);
   let firstConstraintPoint=select(firstPoint+offset-axis*coordinate,firstPoint,angular);
   generalConstraintRow(index,component,firstConstraintPoint,secondPoint,axis,coordinate,warm,true);
  }return;
 }
 var axis=vec3f(0);var coordinate=0.0;
 if(!angular){
  let localOffset=rotate(vec4f(-firstRotation.xyz,firstRotation.w),offset)*constraint.axes.xyz;
  coordinate=length(localOffset);axis=localOffset/max(coordinate,1e-20);
  if(count==1.0){axis=constraint.axes.xyz;coordinate=dot(localOffset,axis);}
  if(length(axis)<0.5){for(var component=0u;component<3u;component++){if(constraint.axes[component]>0.0){axis[component]=1.0;break;}}}
  axis=rotate(firstRotation,axis);
 }else if(count==1.0){
  let basis=constraint.axes.xyz;let projection=dot(relative.xyz,basis);
  coordinate=2.0*atan2(projection,relative.w);
  // The twist-coordinate gradient changes under swing; a fixed axis loses this coupling.
  let denominator=max(relative.w*relative.w+projection*projection,1e-12);
  let gradient=(relative.w*relative.w*basis+relative.w*cross(relative.xyz,basis)+projection*relative.xyz)/denominator;
  axis=rotate(firstRotation,gradient);
 }else if(count==2.0){
  let remaining=vec3f(1)-constraint.axes.xyz;let firstAxis=rotate(firstRotation,remaining);let secondAxis=rotate(secondRotation,remaining);
  let perpendicular=cross(firstAxis,secondAxis);let sine=length(perpendicular);
  coordinate=atan2(sine,clamp(dot(firstAxis,secondAxis),-1.0,1.0));axis=perpendicular/max(sine,1e-20);
  if(sine<1e-6){for(var component=0u;component<3u;component++){if(constraint.axes[component]>0.0){var basis=vec3f(0);basis[component]=1.0;axis=rotate(firstRotation,basis);break;}}}
 }else{
  let sine=length(relative.xyz);coordinate=2.0*atan2(sine,relative.w);axis=rotate(firstRotation,relative.xyz/max(sine,1e-20));
  if(sine<1e-6){axis=rotate(firstRotation,vec3f(1,0,0));}
 }
 let firstConstraintPoint=select(firstPoint+offset-axis*coordinate,firstPoint,angular);
 generalConstraintRow(index,0u,firstConstraintPoint,secondPoint,axis,coordinate,warm,false);
}
`}function Dt(e,t,n){if(e.length>64)throw Error(`Unsupported joint configuration`);for(let r of e){if(![`distance`,`fixed`,`hinge`,`slider`,`general`].includes(r.type)||r.first===r.second||[r.first,r.second].some(e=>!Number.isInteger(e)||e<0||e>=t.length))throw Error(`Invalid joint bodies`);let e=[r.first,r.second].map(e=>{let n=t[e];return n.mode??((n.mass??1)===0?`static`:`dynamic`)});if(e.every(e=>e===`static`))throw Error(`Invalid joint bodies`);if(n===`parallel`&&(r.type!==`distance`||!e.includes(`static`)||!e.includes(`dynamic`)))throw Error(`Unsupported parallel joint`);r.type===`general`&&Tt(r);for(let e of[r.firstFrame,r.secondFrame]){if(e?.position&&(e.position.length!==3||!e.position.every(e=>Number.isFinite(Math.fround(e)))))throw Error(`Invalid joint anchor`);e?.orientation&&X(e.orientation)}if(r.type===`distance`&&(!Number.isFinite(Math.fround(r.distance))||r.distance<0))throw Error(`Invalid joint distance`);let i=r.type===`distance`?r.spring:void 0,a=r.type===`hinge`||r.type===`slider`?r.motor:void 0;if([i?.stiffness,i?.damping,a?.stiffness,a?.damping].some(e=>e!==void 0&&(!Number.isFinite(Math.fround(e))||e<0))||a?.position!==void 0&&!Number.isFinite(Math.fround(a.position)))throw Error(`Invalid joint drive`);if(r.type===`hinge`||r.type===`slider`){if(r.type===`hinge`&&a?.position!==void 0&&Math.abs(a.position)>Math.PI)throw Error(`Invalid hinge target`);if(r.limits&&(r.limits.length!==2||!r.limits.every(e=>Number.isFinite(Math.fround(e)))||r.limits[0]>r.limits[1]||r.type===`hinge`&&(r.limits[0]<=-Math.PI||r.limits[1]>=Math.PI)))throw Error(`Invalid joint limits`);if(r.motor&&(!Number.isFinite(Math.fround(r.motor.velocity??0))||!Number.isFinite(Math.fround(r.motor.maximumForce))||r.motor.maximumForce<0))throw Error(`Invalid joint motor`)}}}function Ot(e,t){if(!e.length)return`fn jointActive(body:u32)->bool{return false;} fn jointExcluded(first:u32,second:u32)->bool{return false;}`;let n=e=>`vec${e.length}f(${e.map(e=>`${Math.fround(e)}`).join(`,`)})`,r=(e,t)=>`${n(t?.position??[0,0,0])},${n(X(t?.orientation??[0,0,0,1]))}`,i=e.map(e=>{let t=e.type===`hinge`||e.type===`slider`?e:void 0;return`Joint(vec4u(${e.first},${e.second},${[`distance`,`fixed`,`hinge`,`slider`,`general`].indexOf(e.type)},${+!!e.collideConnected}),${r(e.first,e.firstFrame)},${r(e.second,e.secondFrame)},${n([e.type===`distance`?e.distance:0,t?.limits?.[0]??0,t?.limits?.[1]??0,+!!t?.limits])},${n([t?.motor?.velocity??0,t?.motor?.maximumForce??0,+!!t?.motor,0])},${n([t?.motor?.position??0,t?.motor?.stiffness??30,t?.motor?.damping??5,t?.motor?.position===void 0?0:1])},${n([e.type===`distance`?e.spring?.stiffness??0:0,e.type===`distance`?e.spring?.damping??0:0,e.type===`distance`&&e.spring?1:0,0])})`});return`
struct Joint { identifiers:vec4u, firstAnchor:vec3f, firstFrame:vec4f, secondAnchor:vec3f, secondFrame:vec4f, limits:vec4f, motor:vec4f, drive:vec4f, spring:vec4f }
const JOINTS:array<Joint,${e.length}>=array<Joint,${e.length}>(${i.join(`,`)});
fn liveJoint(index:u32)->Joint {
 var joint=JOINTS[index];let state=targets.joints[index];
 joint.identifiers.w=u32(state.control.y);joint.limits=state.limits;joint.motor=state.motor;joint.drive=state.drive;joint.spring=state.spring;return joint;
}
${Et()}
fn jointActive(body:u32)->bool {for(var index=0u;index<${e.length}u;index++){let joint=liveJoint(index);if(targets.joints[index].control.x<0.5){continue;}if(joint.identifiers.x==body||joint.identifiers.y==body){let first=joint.identifiers.x;let second=joint.identifiers.y;if(joint.motor.z>0.0 || generalJointDriven(index) || (bodies.bodies[first].motion.x==2.0 && length(velocities[first].xyz)+length(angularVelocities[first].xyz)>1e-6) || (bodies.bodies[second].motion.x==2.0 && length(velocities[second].xyz)+length(angularVelocities[second].xyz)>1e-6)){return true;}}}return false;}
fn connectJoints(){for(var index=0u;index<${e.length}u;index++){if(targets.joints[index].control.x<0.5){continue;}let joint=liveJoint(index);let first=joint.identifiers.x;let second=joint.identifiers.y;if(dynamic(first)&&dynamic(second)){let firstRoot=root(first);let secondRoot=root(second);sleepStates[max(firstRoot,secondRoot)].z=f32(min(firstRoot,secondRoot));}}}
fn jointExcluded(first:u32,second:u32)->bool {for(var index=0u;index<${e.length}u;index++){let identifiers=liveJoint(index).identifiers;if(targets.joints[index].control.x>0.5&&identifiers.w==0u&&((identifiers.x==first&&identifiers.y==second)||(identifiers.y==first&&identifiers.x==second))){return true;}}return false;}
fn jointMass(first:u32,second:u32,firstPoint:vec3f,secondPoint:vec3f,axis:vec3f,angular:bool)->f32 {
 if(angular){return dot(axis,inverseInertia(first,axis)+inverseInertia(second,axis));}
 let firstLever=firstPoint-positions[first].xyz;let secondLever=secondPoint-positions[second].xyz;
 return velocities[first].w+velocities[second].w+dot(axis,cross(inverseInertia(first,cross(firstLever,axis)),firstLever)+cross(inverseInertia(second,cross(secondLever,axis)),secondLever));
}
fn jointVelocity(first:u32,second:u32,firstPoint:vec3f,secondPoint:vec3f,axis:vec3f,angular:bool)->f32 {
 if(angular){return dot(angularVelocities[second].xyz-angularVelocities[first].xyz,axis);}
 return dot(pointVelocity(second,secondPoint)-pointVelocity(first,firstPoint),axis);
}
fn jointImpulse(first:u32,second:u32,firstPoint:vec3f,secondPoint:vec3f,axis:vec3f,impulse:f32,angular:bool){
 if(angular){if(dynamic(first)){angularVelocities[first]=vec4f(angularVelocities[first].xyz-inverseInertia(first,axis*impulse),0);}if(dynamic(second)){angularVelocities[second]=vec4f(angularVelocities[second].xyz+inverseInertia(second,axis*impulse),0);}}
 else{applyImpulse(first,firstPoint,-axis*impulse);applyImpulse(second,secondPoint,axis*impulse);}
}
fn jointRow(index:u32,row:u32,first:u32,second:u32,firstPoint:vec3f,secondPoint:vec3f,axis:vec3f,error:f32,angular:bool,spring:vec4f,warm:bool){
 let previous=targets.joints[index].impulses[row];
 if(warm){let retained=previous*settings.stability.x;targets.joints[index].impulses[row]=retained;jointImpulse(first,second,firstPoint,secondPoint,axis,retained,angular);return;}
 let mass=jointMass(first,second,firstPoint,secondPoint,axis,angular);if(mass<=1e-20){return;}
 var softness=0.0;var bias=clamp(settings.stability.y*error/settings.gravity.w,-settings.stability.z,settings.stability.z);
 if(spring.z>0){softness=1.0/max(1e-20,settings.gravity.w*(spring.y+settings.gravity.w*spring.x));bias=error*settings.gravity.w*spring.x*softness;}
 let increment=-(jointVelocity(first,second,firstPoint,secondPoint,axis,angular)+bias+softness*previous)/(mass+softness);
 targets.joints[index].impulses[row]=previous+increment;jointImpulse(first,second,firstPoint,secondPoint,axis,increment,angular);
}
fn solveJoints(warm:bool){
 for(var index=0u;index<${e.length}u;index++){
  if(targets.joints[index].control.x<0.5){continue;}
  let joint=liveJoint(index);let first=joint.identifiers.x;let second=joint.identifiers.y;let kind=joint.identifiers.z;
  if((!dynamic(first)||sleepStates[first].y>0.5)&&(!dynamic(second)||sleepStates[second].y>0.5)){continue;}
  var firstPoint=positions[first].xyz+rotate(orientations[first],joint.firstAnchor-bodyCenter(first));let secondPoint=positions[second].xyz+rotate(orientations[second],joint.secondAnchor-bodyCenter(second));
  let firstRotation=multiplyRotation(orientations[first],joint.firstFrame);let secondRotation=multiplyRotation(orientations[second],joint.secondFrame);
  let offset=secondPoint-firstPoint;
  if(kind==4u){solveGeneralJoint(index,firstPoint,secondPoint,firstRotation,secondRotation,warm);continue;}
  // A slider constrains a point on the moving axis, not the fixed frame origin.
  if(kind==3u){let axis=rotate(firstRotation,vec3f(0,0,1));firstPoint+=axis*dot(offset,axis);}
  if(kind==0u){let distance=length(offset);let axis=select(rotate(firstRotation,vec3f(1,0,0)),offset/max(distance,1e-20),distance>1e-8);jointRow(index,0u,first,second,firstPoint,secondPoint,axis,distance-joint.limits.x,false,joint.spring,warm);continue;}
  for(var component=0u;component<select(3u,2u,kind==3u);component++){var basis=vec3f(0);basis[component]=1;let axis=rotate(firstRotation,basis);jointRow(index,component,first,second,firstPoint,secondPoint,axis,dot(offset,axis),false,vec4f(0),warm);}
  var relative=multiplyRotation(secondRotation,vec4f(-firstRotation.xyz,firstRotation.w));if(relative.w<0){relative=-relative;}
  let sine=length(relative.xyz);let rotationError=relative.xyz*(2.0*atan2(sine,relative.w)/max(sine,1e-20));
  for(var component=0u;component<select(3u,2u,kind==2u);component++){var basis=vec3f(0);basis[component]=1;let axis=rotate(firstRotation,basis);jointRow(index,3u+component,first,second,firstPoint,secondPoint,axis,dot(rotationError,axis),true,vec4f(0),warm);}
  if(kind==1u){continue;}
  let angular=kind==2u;let axis=rotate(firstRotation,vec3f(0,0,1));
  let localRotation=multiplyRotation(vec4f(-firstRotation.xyz,firstRotation.w),secondRotation);
  var angle=2.0*atan2(localRotation.z,localRotation.w);if(angle>3.14159265){angle-=6.2831853;}if(angle < -3.14159265){angle+=6.2831853;}
  let coordinate=select(dot(offset,axis),angle,angular);let mass=jointMass(first,second,firstPoint,secondPoint,axis,angular);if(mass<=1e-20){continue;}
  if(joint.motor.z>0){
   let previous=targets.joints[index].impulses[6];let limit=joint.motor.y*settings.gravity.w;
   var desired=joint.motor.x;var softness=0.0;
   if(joint.drive.w>0){softness=1.0/max(1e-20,settings.gravity.w*(joint.drive.z+settings.gravity.w*joint.drive.y));desired-= (coordinate-joint.drive.x)*settings.gravity.w*joint.drive.y*softness;}
   let increment=(desired-jointVelocity(first,second,firstPoint,secondPoint,axis,angular)-softness*previous)/(mass+softness);
   let accumulated=clamp(select(previous+increment,previous*settings.stability.x,warm),-limit,limit);
   jointImpulse(first,second,firstPoint,secondPoint,axis,select(accumulated-previous,accumulated,warm),angular);targets.joints[index].impulses[6]=accumulated;
  }
  if(joint.limits.w>0){
   // Limits are unilateral: discard a cached impulse when the active side changes.
   let previous=targets.joints[index].impulses[7];let minimum=(joint.limits.y-coordinate)/settings.gravity.w;let maximum=(joint.limits.z-coordinate)/settings.gravity.w;
   let speed=jointVelocity(first,second,firstPoint,secondPoint,axis,angular);
   var accumulated=previous+(clamp(speed,minimum,maximum)-speed)/mass;
   if(coordinate<joint.limits.y){accumulated=max(0.0,accumulated);}else if(coordinate>joint.limits.z){accumulated=min(0.0,accumulated);}
   if(warm){accumulated=0.0;}
   jointImpulse(first,second,firstPoint,secondPoint,axis,select(accumulated-previous,0.0,warm),angular);targets.joints[index].impulses[7]=accumulated;
  }
 }
}
`}function kt(e){let t=new Float32Array(44),n=e.type===`hinge`||e.type===`slider`?e:void 0;t.set([e.enabled===!1?0:1,+!!e.collideConnected,0,0],8),t.set([e.type===`distance`?e.distance:0,n?.limits?.[0]??0,n?.limits?.[1]??0,+!!n?.limits],12),t.set([n?.motor?.velocity??0,n?.motor?.maximumForce??0,+!!n?.motor,0],16),t.set([n?.motor?.position??0,n?.motor?.stiffness??30,n?.motor?.damping??5,n?.motor?.position===void 0?0:1],20),t.set([e.type===`distance`?e.spring?.stiffness??0:0,e.type===`distance`?e.spring?.damping??0:0,e.type===`distance`&&e.spring?1:0,0],24);let r=e.type===`general`?e:void 0;t.set([...[0,1,2].map(e=>+!!r?.axes.includes(e)),+!!r?.angular],28),t.set([r?.minimum??-1e30,r?.maximum??1e30,r?.stiffness??0,r?.damping??0],32);let i=r?.drive;return t.set([r?.stiffness===void 0?0:1,+!!i,+(i?.mode===`acceleration`),i?.maximumForce??1e30],36),t.set([i?.positionTarget??0,i?.velocityTarget??0,i?.stiffness??0,i?.damping??0],40),t}function At(e,t,n,r,i,a,o,s=0,c=!1,l=!1,u=!1,d=0,f=0,p=!1,m=0){let h=Math.ceil((e*12+t*26)/4)*4,g=Math.ceil((h+r)/64)*64,_=Math.ceil((g+n*2)/64)*64,v=i?_+8:h+Math.max(4,r),y=Math.ceil((4+e*5+n*2)/4)*16+n*64+Math.ceil((n*2+e)/4)*16,b=[...[`positions`,`orientations`,`velocities`,`angular-velocities`,`sleep`].map(t=>({name:t,byteLength:e*16,uniform:!1})),{name:`targets`,byteLength:f?wt(e,f,n,p).byteLength:Math.ceil((e*32+(i?32+n*8:16))/16)*16+d*176,uniform:!1},{name:`manifolds`,byteLength:n*416,uniform:!1},{name:`bodies`,byteLength:v*4,uniform:!1},{name:`settings`,byteLength:64,uniform:!0},{name:`control-settings`,byteLength:64,uniform:!0},{name:`simulation-statistics`,byteLength:64,uniform:!1},...s?[{name:`contact-events`,byteLength:16+s*64,uniform:!1},{name:`contact-history`,byteLength:n*16,uniform:!1}]:[],...c?[{name:`query-settings`,byteLength:48,uniform:!0},{name:`query-selection`,byteLength:Math.max(4,t*4),uniform:!1},{name:`query-output`,byteLength:16+Math.max(1,t)*48,uniform:!1}]:[],...m?[{name:`query-batch-commands`,byteLength:m*48,uniform:!1},{name:`query-batch-results`,byteLength:m*64,uniform:!1}]:[],...a?[{name:`mesh-tasks`,byteLength:3145744,uniform:!1}]:[],...o?[{name:`parallel-state`,byteLength:y,uniform:!1},{name:`parallel-dispatch`,byteLength:48,uniform:!1}]:[],...i?[{name:`minima`,byteLength:t*12,uniform:!1},{name:`maxima`,byteLength:t*12,uniform:!1},{name:`object-attributes`,byteLength:t*4,uniform:!1}]:[]];if(u&&b.push({name:`continuous-previous`,byteLength:e*16,uniform:!1},{name:`continuous-selection`,byteLength:e*4,uniform:!1},{name:`continuous-status`,byteLength:e*16,uniform:!1}),l){b.push({name:`state-validity`,byteLength:e*4,uniform:!1});let t=[`positions`,`orientations`,`velocities`,`angular-velocities`,`sleep`,...f?[]:[`targets`,`manifolds`]].map((e,t)=>({name:`checkpoint-${t}`,byteLength:b.find(t=>t.name===e).byteLength,uniform:!1}));b.push(...t)}return{geometryOffset:h,pairOffset:g,diagnosticOffset:_,metadataLength:v,parallelByteLength:y,buffers:b}}var jt=`
struct SurfacePoint { point:vec3f, distance:f32, complete:u32 }
fn closestSegment(point:vec3f,first:vec3f,second:vec3f)->vec3f{
 let edge=second-first;return first+edge*clamp(dot(point-first,edge)/max(dot(edge,edge),1e-30),0.0,1.0);
}
fn closestTriangle(point:vec3f,first:vec3f,second:vec3f,third:vec3f)->vec3f{
 let firstEdge=second-first;let secondEdge=third-first;let normal=cross(firstEdge,secondEdge);
 let squared=dot(normal,normal);
 if(squared>0.0){
  let projected=point-normal*(dot(point-first,normal)/squared);
  if(dot(cross(second-first,projected-first),normal)>=0.0&&dot(cross(third-second,projected-second),normal)>=0.0&&dot(cross(first-third,projected-third),normal)>=0.0){return projected;}
 }
 var nearest=closestSegment(point,first,second);
 for(var edge=0u;edge<2u;edge++){
  let candidate=closestSegment(point,select(third,second,edge==0u),select(first,third,edge==0u));
  if(distance(point,candidate)<distance(point,nearest)){nearest=candidate;}
 }
 return nearest;
}
fn closestSurface(collider:u32,point:vec3f)->SurfacePoint{
 let shape=bodies.colliders[collider].shape;var nearest=point;var inside=false;var complete=1u;
 if(shape.w==0.0){let magnitude=length(point);nearest=point/max(magnitude,1e-20)*shape.x;if(magnitude==0.0){nearest=vec3f(shape.x,0,0);}inside=magnitude<=shape.x;}
 else if(shape.w==1.0){nearest=clamp(point,-shape.xyz,shape.xyz);inside=all(abs(point)<=shape.xyz);}
 else if(shape.w==6.0){nearest=vec3f(point.x,0,point.z);if(shape.x>0.0){nearest.x=clamp(point.x,-shape.x,shape.x);}if(shape.y>0.0){nearest.z=clamp(point.z,-shape.y,shape.y);}}
 else if(shape.w==5.0){
  let radial=length(point.xz);let direction=select(vec2f(1,0),point.xz/max(radial,1e-20),radial>1e-20);
  let flattened=vec3f(radial,point.y,0);let bottom=vec3f(shape.x,-shape.z*0.5,0);let top=vec3f(shape.y,shape.z*0.5,0);
  var closest=closestSegment(flattened,bottom,top);
  let bottomCap=vec3f(clamp(radial,0.0,shape.x),bottom.y,0);let topCap=vec3f(clamp(radial,0.0,shape.y),top.y,0);
  if(distance(flattened,bottomCap)<distance(flattened,closest)){closest=bottomCap;}
  if(distance(flattened,topCap)<distance(flattened,closest)){closest=topCap;}
  nearest=vec3f(direction.x*closest.x,closest.y,direction.y*closest.x);
  inside=point.y>=bottom.y&&point.y<=top.y&&radial<=mix(shape.x,shape.y,clamp((point.y-bottom.y)/max(shape.z,1e-20),0.0,1.0));
 }else if(shape.w==4.0){
  let bottom=vec3f(0,-shape.z*0.5,0);let top=vec3f(0,shape.z*0.5,0);
  if(abs(shape.y-shape.x)>=shape.z){let center=select(bottom,top,shape.y>=shape.x);let radius=max(shape.x,shape.y);let delta=point-center;nearest=center+select(vec3f(1,0,0),delta/max(length(delta),1e-20),length(delta)>1e-20)*radius;inside=length(delta)<=radius;}
  else{
   let slope=(shape.y-shape.x)/shape.z;let radial=length(point.xz);let direction=select(vec2f(1,0),point.xz/max(radial,1e-20),radial>1e-20);
   let tangent=vec3f(sqrt(max(0.0,1.0-slope*slope)),-slope,0);
   let flattened=vec3f(radial,point.y,0);var closest=closestSegment(flattened,bottom+tangent*shape.x,top+tangent*shape.y);
   let bottomDirection=(flattened-bottom)/max(length(flattened-bottom),1e-20);let topDirection=(flattened-top)/max(length(flattened-top),1e-20);
   let bottomPoint=bottom+bottomDirection*shape.x;let topPoint=top+topDirection*shape.y;
   if(bottomDirection.y<=-slope&&distance(flattened,bottomPoint)<distance(flattened,closest)){closest=bottomPoint;}
   if(topDirection.y>=-slope&&distance(flattened,topPoint)<distance(flattened,closest)){closest=topPoint;}
   nearest=vec3f(direction.x*closest.x,closest.y,direction.y*closest.x);
   inside=length(flattened-bottom)<=shape.x||length(flattened-top)<=shape.y||(point.y>=bottom.y-shape.x*slope&&point.y<=top.y-shape.y*slope&&dot(flattened-bottom,tangent)<=shape.x);
  }
 }else{
  var best=3.402823e38;var work=0u;var node=0u;
  let nodeOffset=u32(bodies.colliders[collider].policies.z);let nodeCount=u32(bodies.colliders[collider].policies.w);
  // Convex containment uses oriented face half-spaces. Triangle meshes retain surface semantics.
  inside=shape.w==2.0;
  if(inside){for(var triangle=0u;triangle<u32(bodies.colliders[collider].padding.w);triangle++){
   if(work>=MESH_TRAVERSAL_BUDGET){complete=0u;break;}work++;
   let first=triangleVertex(collider,triangle,0u);let second=triangleVertex(collider,triangle,1u);let third=triangleVertex(collider,triangle,2u);
   if(dot(point-first,cross(second-first,third-first))>0.0){inside=false;break;}
  }}
  loop{
   if(node>=nodeCount){break;}if(work>=MESH_TRAVERSAL_BUDGET){complete=0u;break;}work++;
   let lower=readGeometry(nodeOffset+node*3u);let upper=readGeometry(nodeOffset+node*3u+1u);
   if(any(lower.xyz>upper.xyz)||distance(point,clamp(point,lower.xyz,upper.xyz))>best){node=u32(lower.w);continue;}
   if(upper.w>0.0){let start=u32(readGeometry(nodeOffset+node*3u+2u).x);
    for(var offset=0u;offset<u32(upper.w);offset++){
     if(work>=MESH_TRAVERSAL_BUDGET){complete=0u;break;}work++;
     if(!meshTriangleActive(collider,start+offset)){continue;}
     let candidate=closestTriangle(point,triangleVertex(collider,start+offset,0u),triangleVertex(collider,start+offset,1u),triangleVertex(collider,start+offset,2u));
     let separation=distance(point,candidate);if(separation<best){best=separation;nearest=candidate;}
    }
   }if(complete==0u){break;}node++;
  }
  if(best==3.402823e38){return SurfacePoint(point,best,complete);}
 }
 return SurfacePoint(nearest,select(distance(point,nearest),0.0,inside),complete);
}
struct SphereSweep { point:vec3f, normal:vec3f, distance:f32, hit:u32, complete:u32 }
// Exact rounded-box cast: face rectangles, finite edge cylinders and corner spheres.
// Testing features separately preserves open corners instead of inflating an AABB.
fn sweepBox(origin:vec3f,direction:vec3f,maximumDistance:f32,radius:f32,extent:vec3f)->SphereSweep{
 var result:SphereSweep;result.complete=1u;var nearest=maximumDistance;
 if(radius==0.0){
  var enter=0.0;var leave=maximumDistance;
  for(var coordinate=0u;coordinate<3u;coordinate++){
   if(direction[coordinate]==0.0){if(abs(origin[coordinate])>extent[coordinate]){return result;}}
   else{let first=(-extent[coordinate]-origin[coordinate])/direction[coordinate];let second=(extent[coordinate]-origin[coordinate])/direction[coordinate];let lower=min(first,second);
    if(lower>=enter){enter=lower;result.normal=vec3f(0);result.normal[coordinate]=select(1.0,-1.0,direction[coordinate]>0.0);}leave=min(leave,max(first,second));}
  }
  if(enter<=leave){result.hit=1u;result.distance=enter;result.point=origin+direction*enter;}
  return result;
 }
 let initial=clamp(origin,-extent,extent);let initialDelta=origin-initial;
 if(length(initialDelta)<=radius){result.hit=1u;result.point=initial;result.normal=initialDelta/max(length(initialDelta),1e-20);return result;}
 for(var coordinate=0u;coordinate<3u;coordinate++){
  let first=(coordinate+1u)%3u;let second=(coordinate+2u)%3u;
  for(var side=0u;side<2u;side++){
   let sign=select(-1.0,1.0,side==1u);
   if(direction[coordinate]*sign>=0.0){continue;}
   let travelled=(sign*(extent[coordinate]+radius)-origin[coordinate])/direction[coordinate];
   let center=origin+direction*travelled;
   if(travelled>=0.0&&travelled<=nearest&&abs(center[first])<=extent[first]&&abs(center[second])<=extent[second]){
    nearest=travelled;result.hit=1u;result.normal=vec3f(0);result.normal[coordinate]=sign;
   }
  }
  for(var corner=0u;corner<4u;corner++){
   var center=vec3f(0);center[first]=select(-extent[first],extent[first],(corner&1u)!=0u);center[second]=select(-extent[second],extent[second],(corner&2u)!=0u);
   var delta=origin-center;delta[coordinate]=0.0;var radialDirection=direction;radialDirection[coordinate]=0.0;
   let squared=dot(radialDirection,radialDirection);if(squared==0.0){continue;}
   let projection=dot(delta,radialDirection)/squared;let perpendicular=delta-radialDirection*projection;
   let discriminant=(radius*radius-dot(perpendicular,perpendicular))/squared;if(discriminant < -1e-6*radius*radius/squared){continue;}
   let travelled=-projection-sqrt(max(0.0,discriminant));let point=origin+direction*travelled;
   if(travelled>=0.0&&travelled<=nearest&&abs(point[coordinate])<=extent[coordinate]){
    nearest=travelled;result.hit=1u;center[coordinate]=point[coordinate];result.normal=(point-center)/max(radius,1e-20);
   }
  }
 }
 for(var corner=0u;corner<8u;corner++){
  let center=select(-extent,extent,vec3u(corner&1u,corner&2u,corner&4u)!=vec3u(0));
  let delta=origin-center;let projection=dot(delta,direction);let perpendicular=delta-direction*projection;
  let discriminant=radius*radius-dot(perpendicular,perpendicular);if(discriminant < -1e-6*radius*radius){continue;}
  let travelled=-projection-sqrt(max(0.0,discriminant));
  if(travelled>=0.0&&travelled<=nearest){nearest=travelled;result.hit=1u;result.normal=(origin+direction*travelled-center)/max(radius,1e-20);}
 }
 if(result.hit!=0u){result.distance=nearest;result.point=origin+direction*nearest-result.normal*radius;}
 return result;
}
// Drop the dominant normal component for ray edge tests. An on-edge ray can
// otherwise look outside when the computed plane intersection rounds off-plane.
fn rayTriangleEdge(edge:vec3f,offset:vec3f,normal:vec3f,axis:u32)->bool{
 let horizontal=(axis+1u)%3u;let vertical=(axis+2u)%3u;
 return (edge[horizontal]*offset[vertical]-edge[vertical]*offset[horizontal])*normal[axis]>=0.0;
}
// A triangle's sphere expansion is convex. Ignore only a departing initial touch
// on that triangle; other triangles in the same nonconvex mesh remain candidates.
fn sweepTriangle(origin:vec3f,direction:vec3f,maximumDistance:f32,radius:f32,first:vec3f,second:vec3f,third:vec3f,skipSeparating:bool)->SphereSweep{
 var result:SphereSweep;result.complete=1u;var nearest=maximumDistance;
 let firstEdge=second-first;let secondEdge=third-first;
 let edgeScale=max(max(max(abs(firstEdge.x),abs(firstEdge.y)),abs(firstEdge.z)),max(max(abs(secondEdge.x),abs(secondEdge.y)),abs(secondEdge.z)));
 let rawNormal=cross(firstEdge/max(edgeScale,1e-30),secondEdge/max(edgeScale,1e-30));
 let normal=rawNormal/max(length(rawNormal),1e-20);
 let initial=closestTriangle(origin,first,second,third);let delta=origin-initial;
 let tolerance=max(1e-8,min(1e-5,radius*1e-5));
 if(length(delta)<=radius+tolerance){
  result.normal=select(normal,(delta)/max(length(delta),1e-20),length(delta)>0.0);
  if(skipSeparating&&dot(direction,result.normal)>=0.0){return result;}
  result.hit=1u;result.point=initial;return result;
 }
 let denominator=dot(direction,normal);
 // Clip a coplanar zero-radius ray against the triangle's three inward half-spaces.
 // A parallel offset ray remains a miss; coplanar picking retains edge intersections.
 if(radius==0.0&&denominator==0.0&&abs(dot(origin-first,normal))<=tolerance){
  var enter=0.0;var leave=maximumDistance;var enterNormal=normal;
  let corners=array<vec3f,3>(first,second,third);
  for(var edge=0u;edge<3u;edge++){
   let start=corners[edge];let side=(corners[(edge+1u)%3u]-start)/edgeScale;
   let offset=dot(cross(side,(origin-start)/edgeScale),normal);
   let change=dot(cross(side,direction/edgeScale),normal);
   if(change==0.0){if(offset<0.0){return result;}}
   else{let boundary=-offset/change;if(change>0.0){if(boundary>=enter){enter=boundary;enterNormal=normalize(cross(side,normal));}}else{leave=min(leave,boundary);}}
  }
  if(enter<=leave){result.hit=1u;result.distance=enter;result.point=origin+direction*enter;result.normal=enterNormal;}
  return result;
 }
 if(abs(denominator)>0.0){for(var side=0u;side<2u;side++){
  let sign=select(-1.0,1.0,side==1u);if(denominator*sign>=0.0){continue;}
  let travelled=(sign*radius-dot(origin-first,normal))/denominator;
  let point=origin+direction*travelled-normal*(sign*radius);
  if(travelled<0.0||travelled>nearest){continue;}
  let firstSide=(second-first)/edgeScale;let secondSide=(third-second)/edgeScale;let thirdSide=(first-third)/edgeScale;
  let firstOffset=(point-first)/edgeScale;let secondOffset=(point-second)/edgeScale;let thirdOffset=(point-third)/edgeScale;
  var inside=false;
  if(radius==0.0){
   let magnitude=abs(normal);
   var axis=select(0u,1u,magnitude.y>magnitude.x);
   if(magnitude.z>magnitude[axis]){axis=2u;}
   inside=rayTriangleEdge(firstSide,firstOffset,normal,axis)&&rayTriangleEdge(secondSide,secondOffset,normal,axis)&&rayTriangleEdge(thirdSide,thirdOffset,normal,axis);
  }else{
   inside=dot(cross(firstSide,firstOffset),normal)>=0.0&&dot(cross(secondSide,secondOffset),normal)>=0.0&&dot(cross(thirdSide,thirdOffset),normal)>=0.0;
  }
  if(inside){nearest=travelled;result.hit=1u;result.normal=normal*sign;}
 }}
 if(radius>0.0){
  var vertices=array<vec3f,3>(first,second,third);
  for(var edge=0u;edge<3u;edge++){
   let start=vertices[edge];let segment=vertices[(edge+1u)%3u]-start;
   let segmentLength=length(segment);let axis=segment/max(segmentLength,1e-20);
   let offset=origin-start;let radial=offset-axis*dot(offset,axis);let radialDirection=direction-axis*dot(direction,axis);
   let squared=dot(radialDirection,radialDirection);
   if(squared>0.0){
    let projection=dot(radial,radialDirection)/squared;let perpendicular=radial-radialDirection*projection;
    let discriminant=(radius*radius-dot(perpendicular,perpendicular))/squared;
    if(discriminant>=-1e-6*radius*radius/squared){
     let travelled=-projection-sqrt(max(0.0,discriminant));let center=origin+direction*travelled;let along=dot(center-start,axis);
     if(travelled>=0.0&&travelled<=nearest&&along>=0.0&&along<=segmentLength){nearest=travelled;result.hit=1u;result.normal=(center-start-axis*along)/radius;}
    }
   }
   let projection=dot(offset,direction);let perpendicular=offset-direction*projection;
   let discriminant=radius*radius-dot(perpendicular,perpendicular);
   if(discriminant>=-1e-6*radius*radius){
    let travelled=-projection-sqrt(max(0.0,discriminant));
    if(travelled>=0.0&&travelled<=nearest){nearest=travelled;result.hit=1u;result.normal=(origin+direction*travelled-start)/radius;}
   }
  }
 }
 if(result.hit!=0u){result.distance=nearest;result.point=origin+direction*nearest-result.normal*radius;}
 return result;
}
fn intersectsSweepBounds(origin:vec3f,direction:vec3f,maximumDistance:f32,lower:vec3f,upper:vec3f)->bool{
 var enter=0.0;var leave=maximumDistance;
 for(var coordinate=0u;coordinate<3u;coordinate++){
  if(direction[coordinate]==0.0){if(origin[coordinate]<lower[coordinate]||origin[coordinate]>upper[coordinate]){return false;}}
  else{let first=(lower[coordinate]-origin[coordinate])/direction[coordinate];let second=(upper[coordinate]-origin[coordinate])/direction[coordinate];enter=max(enter,min(first,second));leave=min(leave,max(first,second));}
 }
 return enter<=leave;
}
fn sweepMesh(collider:u32,origin:vec3f,direction:vec3f,maximumDistance:f32,radius:f32,skipSeparating:bool)->SphereSweep{
 var result:SphereSweep;result.complete=1u;var nearest=maximumDistance;var work=0u;var node=0u;
 let nodeOffset=u32(bodies.colliders[collider].policies.z);let nodeCount=u32(bodies.colliders[collider].policies.w);
 loop{
  if(node>=nodeCount){break;}if(work>=MESH_TRAVERSAL_BUDGET){result.complete=0u;return result;}work++;
  let lower=readGeometry(nodeOffset+node*3u);let upper=readGeometry(nodeOffset+node*3u+1u);
  if(any(lower.xyz>upper.xyz)||!intersectsSweepBounds(origin,direction,nearest,lower.xyz-vec3f(radius),upper.xyz+vec3f(radius))){node=u32(lower.w);continue;}
  if(upper.w>0.0){let start=u32(readGeometry(nodeOffset+node*3u+2u).x);
   for(var offset=0u;offset<u32(upper.w);offset++){
    if(work>=MESH_TRAVERSAL_BUDGET){result.complete=0u;return result;}work++;
    if(!meshTriangleActive(collider,start+offset)){continue;}
    let candidate=sweepTriangle(origin,direction,nearest,radius,triangleVertex(collider,start+offset,0u),triangleVertex(collider,start+offset,1u),triangleVertex(collider,start+offset,2u),skipSeparating);
    if(candidate.hit!=0u){nearest=candidate.distance;result=candidate;}
   }
  }node++;
 }
 return result;
}
fn sweepSphere(collider:u32,origin:vec3f,direction:vec3f,maximumDistance:f32,radius:f32,skipSeparating:bool)->SphereSweep{
 var result:SphereSweep;result.complete=1u;var travelled=0.0;
 let shape=bodies.colliders[collider].shape;
 if(shape.w==6.0&&shape.z==0.0&&origin.y<0.0){return result;}
 if(shape.w==3.0){return sweepMesh(collider,origin,direction,maximumDistance,radius,skipSeparating);}
 if(shape.w==1.0){return sweepBox(origin,direction,maximumDistance,radius,shape.xyz);}
 if(shape.w==0.0){
  let inflated=shape.x+radius;let projection=dot(origin,direction);
  let perpendicular=origin-direction*projection;let discriminant=inflated*inflated-dot(perpendicular,perpendicular);
  if(length(origin)>inflated){
   if(discriminant < -1e-6*inflated*inflated){return result;}
   travelled=-projection-sqrt(max(0.0,discriminant));
   if(travelled<0.0||travelled>maximumDistance){return result;}
  }
  let center=origin+direction*travelled;let normal=center/max(length(center),1e-20);
  result.point=normal*shape.x;result.normal=normal;result.distance=travelled;result.hit=1u;return result;
 }
 // Unbounded planes have an exact intersection, including parallel and tangent casts.
 if(shape.w==6.0&&shape.x==0.0&&shape.y==0.0){
  let side=select(-1.0,1.0,origin.y>=0.0);
  if(abs(origin.y)>radius){
   if(direction.y*side>=0.0){return result;}
   travelled=(side*radius-origin.y)/direction.y;
   if(travelled>maximumDistance){return result;}
  }
  let center=origin+direction*travelled;
  result.point=vec3f(center.x,0,center.z);result.normal=vec3f(0,side,0);result.distance=travelled;result.hit=1u;return result;
 }
 // Radius-zero rays still need a local-feature tolerance above float32 roundoff.
 // Never derive this from an elongated world AABB or the whole mesh bounds.
 let tolerance=max(1e-8,min(1e-5,max(radius,contactFeatureScale(collider,-1))*1e-6));
 for(var iteration=0u;iteration<128u;iteration++){
  let center=origin+direction*travelled;let surface=closestSurface(collider,center);
  if(surface.complete==0u){result.complete=0u;return result;}
  let separation=surface.distance-radius;
  if(separation<=tolerance){result.point=surface.point;result.normal=select(vec3f(0),(center-surface.point)/max(length(center-surface.point),1e-20),surface.distance>0.0);result.distance=travelled;result.hit=1u;return result;}
  if(travelled+separation>maximumDistance){return result;}
  let next=travelled+separation;
  if(next<=travelled){result.complete=0u;return result;}travelled=next;
 }
 result.complete=0u;return result;
}
`,Mt=`
struct SupportVertex { difference: vec3f, first: vec3f, second: vec3f }
fn meshVertex(collider:u32, index:u32)->vec3f {return readGeometry(u32(bodies.colliders[collider].padding.x)+index).xyz;}
fn localShapeSupport(collider:u32,direction:vec3f,triangle:i32)->vec3f {
 let shape=bodies.colliders[collider].shape;
 let magnitude=length(direction);let unit=select(vec3f(1,0,0),direction/max(magnitude,1e-20),magnitude>1e-20);
 if(triangle>=0){var best=triangleVertex(collider,u32(triangle),0u);for(var corner=1u;corner<3u;corner++){let candidate=triangleVertex(collider,u32(triangle),corner);if(dot(candidate,direction)>dot(best,direction)){best=candidate;}}return best;}
 if(shape.w==0.0){return unit*shape.x;}
 if(shape.w==1.0){return select(-shape.xyz,shape.xyz,direction>=vec3f(0));}
 if(shape.w==4.0){let bottom=unit*shape.x-vec3f(0,shape.z*0.5,0);let top=unit*shape.y+vec3f(0,shape.z*0.5,0);return select(bottom,top,dot(top,direction)>dot(bottom,direction));}
 if(shape.w==5.0){let radial=length(direction.xz);let ring=select(vec2f(1,0),direction.xz/max(radial,1e-20),radial>1e-20);let bottom=vec3f(ring.x*shape.x,-shape.z*0.5,ring.y*shape.x);let top=vec3f(ring.x*shape.y,shape.z*0.5,ring.y*shape.y);return select(bottom,top,dot(top,direction)>dot(bottom,direction));}
 let nodeOffset=u32(bodies.colliders[collider].policies.z);let nodeCount=u32(bodies.colliders[collider].policies.w);
 var best=meshVertex(collider,0u);var projection=dot(best,direction);var node=0u;
 loop {if(node>=nodeCount){break;}let lower=readGeometry(nodeOffset+node*3u);let upper=readGeometry(nodeOffset+node*3u+1u);
  let bound=dot(select(lower.xyz,upper.xyz,direction>=vec3f(0)),direction);
  if(bound<projection){node=u32(lower.w);continue;}
  if(upper.w>0.0){let start=u32(readGeometry(nodeOffset+node*3u+2u).x);for(var face=0u;face<u32(upper.w);face++){for(var corner=0u;corner<3u;corner++){let candidate=triangleVertex(collider,start+face,corner);let value=dot(candidate,direction);if(value>projection){best=candidate;projection=value;}}}}
  node++;
 }
 return best;
}
fn triangleWeights(point:vec3f,first:vec3f,second:vec3f,third:vec3f)->vec3f {
 let firstEdge=second-first;let secondEdge=third-first;let delta=point-first;let firstProjection=dot(firstEdge,delta);let secondProjection=dot(secondEdge,delta);
 if(firstProjection<=0.0&&secondProjection<=0.0){return vec3f(1,0,0);}
 let secondDelta=point-second;let thirdProjection=dot(firstEdge,secondDelta);let fourthProjection=dot(secondEdge,secondDelta);
 if(thirdProjection>=0.0&&fourthProjection<=thirdProjection){return vec3f(0,1,0);}
 let edgeRegion=firstProjection*fourthProjection-thirdProjection*secondProjection;
 if(edgeRegion<=0.0&&firstProjection>=0.0&&thirdProjection<=0.0){let weight=firstProjection/(firstProjection-thirdProjection);return vec3f(1-weight,weight,0);}
 let thirdDelta=point-third;let fifthProjection=dot(firstEdge,thirdDelta);let sixthProjection=dot(secondEdge,thirdDelta);
 if(sixthProjection>=0.0&&fifthProjection<=sixthProjection){return vec3f(0,0,1);}
 let secondRegion=fifthProjection*secondProjection-firstProjection*sixthProjection;
 if(secondRegion<=0.0&&secondProjection>=0.0&&sixthProjection<=0.0){let weight=secondProjection/(secondProjection-sixthProjection);return vec3f(1-weight,0,weight);}
 let thirdRegion=thirdProjection*sixthProjection-fifthProjection*fourthProjection;
 if(thirdRegion<=0.0&&(fourthProjection-thirdProjection)>=0.0&&(fifthProjection-sixthProjection)>=0.0){let weight=(fourthProjection-thirdProjection)/((fourthProjection-thirdProjection)+(fifthProjection-sixthProjection));return vec3f(0,1-weight,weight);}
 let inverse=1.0/max(thirdRegion+secondRegion+edgeRegion,1e-20);return vec3f(thirdRegion,secondRegion,edgeRegion)*inverse;
}
`;function Nt(e,t,n,r){return`
const CONTINUOUS_CAPACITY:u32=${e}u;
struct ContinuousCandidate { colliders:vec4u, point:vec4f, normal:vec4f }
struct ContinuousBounds { lower:vec4f, upper:vec4f }
struct ContinuousWork {
 count:atomic<u32>, overflow:atomic<u32>, remaining:f32, finished:u32,
 tests:atomic<u32>, peakTests:u32, rounds:u32, axis:u32,
 lastPair:vec4u, lastNormal:vec4f,
 bounds:array<ContinuousBounds,${r}>,
 previousPositions:array<vec4f,BODY_COUNT>, previousOrientations:array<vec4f,BODY_COUNT>,
 finalPositions:array<vec4f,BODY_COUNT>, finalOrientations:array<vec4f,BODY_COUNT>,
 candidates:array<ContinuousCandidate,CONTINUOUS_CAPACITY>
}
@group(0) @binding(15) var<storage,read_write> continuousWork:ContinuousWork;
@group(0) @binding(16) var<storage,read_write> continuousDispatch:array<atomic<u32>,4>;
struct ContinuousDistance { normal:vec3f, distance:f32, point:vec3f, complete:u32 }
fn continuousRotation(rotation:vec4f,angular:vec3f,time:f32)->vec4f {
 let speed=length(angular);if(speed<1e-12){return rotation;}
 let halfAngle=speed*time*0.5;
 return normalize(multiplyRotation(vec4f(angular*(sin(halfAngle)/speed),cos(halfAngle)),rotation));
}
fn continuousVelocity(body:u32)->vec3f {
 return select(velocities[body].xyz,vec3f(0),bodies.bodies[body].motion.x==0.0);
}
fn continuousAngular(body:u32)->vec3f {
 return select(angularVelocities[body].xyz,vec3f(0),bodies.bodies[body].motion.x==0.0);
}
fn continuousPointVelocity(body:u32,point:vec3f,time:f32)->vec3f {
 return continuousVelocity(body)+cross(continuousAngular(body),point-positions[body].xyz-continuousVelocity(body)*time);
}
fn continuousSupport(collider:u32,direction:vec3f,time:f32)->vec3f {
 let body=colliderBody(collider);
 let rotation=continuousRotation(orientations[body],continuousAngular(body),time);
 let colliderOrientation=multiplyRotation(rotation,bodies.colliders[collider].orientation);
 let localDirection=rotate(vec4f(-colliderOrientation.xyz,colliderOrientation.w),direction);
 let shape=bodies.colliders[collider].shape;
 let magnitude=length(localDirection);let unit=localDirection/max(magnitude,1e-20);
 var supportPoint=unit*shape.x;
 // Tied support faces use their center instead of an arbitrary torque-producing corner.
 if(shape.w==1.0){supportPoint=select(-shape.xyz,shape.xyz,localDirection>=vec3f(0));supportPoint=select(supportPoint,vec3f(0),localDirection==vec3f(0));}
 if(shape.w==4.0||shape.w==5.0){
  var bottom=unit*shape.x-vec3f(0,shape.z*0.5,0);var top=unit*shape.y+vec3f(0,shape.z*0.5,0);
  if(shape.w==5.0){
   let radial=length(localDirection.xz);let ring=localDirection.xz/max(radial,1e-20);
   bottom=vec3f(ring.x*shape.x,-shape.z*0.5,ring.y*shape.x);top=vec3f(ring.x*shape.y,shape.z*0.5,ring.y*shape.y);
  }
  let bottomProjection=dot(bottom,localDirection);let topProjection=dot(top,localDirection);
  supportPoint=select(bottom,top,topProjection>bottomProjection);
  if(topProjection==bottomProjection){supportPoint=(bottom+top)*0.5;}
 }
 ${n?`if(shape.w==2.0){
  supportPoint=localShapeSupport(collider,localDirection,-1);
  let projection=dot(supportPoint,localDirection);var total=vec3f(0);var count=0u;
  for(var vertex=0u;vertex<u32(bodies.colliders[collider].padding.y);vertex++){
   let point=meshVertex(collider,vertex);
   if(dot(point,localDirection)==projection){total+=point;count++;}
  }
  if(count>0u){supportPoint=total/f32(count);}
 }`:``}
 return positions[body].xyz+continuousVelocity(body)*time+rotate(rotation,bodies.colliders[collider].position.xyz)+rotate(colliderOrientation,supportPoint);
}
fn continuousVertex(first:u32,second:u32,direction:vec3f,time:f32,scale:f32)->SupportVertex {
 var vertex:SupportVertex;
 vertex.first=continuousSupport(first,direction,time);vertex.second=continuousSupport(second,-direction,time);
 vertex.difference=(vertex.first-vertex.second)/scale;return vertex;
}
// Closest-simplex distance with independently evaluated vertices, segments and faces.
// A support plane supplies a lower bound; its witness supplies an upper bound.
fn continuousDistance(first:u32,second:u32,time:f32,tolerance:f32)->ContinuousDistance {
 // Exact point-to-OBB distance avoids a near-contact smooth-support GJK degeneracy.
 let firstShape=bodies.colliders[first].shape;let secondShape=bodies.colliders[second].shape;
 if(firstShape.w==0.0&&secondShape.w==0.0){
  let firstBody=colliderBody(first);let secondBody=colliderBody(second);
  let firstCenter=positions[firstBody].xyz+continuousVelocity(firstBody)*time+rotate(continuousRotation(orientations[firstBody],continuousAngular(firstBody),time),bodies.colliders[first].position.xyz);
  let secondCenter=positions[secondBody].xyz+continuousVelocity(secondBody)*time+rotate(continuousRotation(orientations[secondBody],continuousAngular(secondBody),time),bodies.colliders[second].position.xyz);
  let offset=firstCenter-secondCenter;let magnitude=length(offset);let normal=offset/max(magnitude,1e-20);
  var exact:ContinuousDistance;exact.complete=1u;exact.distance=max(0.0,magnitude-firstShape.x-secondShape.x);exact.normal=normal;
  exact.point=(firstCenter-normal*firstShape.x+secondCenter+normal*secondShape.x)*0.5;return exact;
 }
 if(firstShape.w==1.0&&secondShape.w==1.0){
  let firstBody=colliderBody(first);let secondBody=colliderBody(second);
  let firstBodyRotation=continuousRotation(orientations[firstBody],continuousAngular(firstBody),time);
  let secondBodyRotation=continuousRotation(orientations[secondBody],continuousAngular(secondBody),time);
  let firstRotation=multiplyRotation(firstBodyRotation,bodies.colliders[first].orientation);
  let secondRotation=multiplyRotation(secondBodyRotation,bodies.colliders[second].orientation);
  let firstCenter=positions[firstBody].xyz+continuousVelocity(firstBody)*time+rotate(firstBodyRotation,bodies.colliders[first].position.xyz);
  let secondCenter=positions[secondBody].xyz+continuousVelocity(secondBody)*time+rotate(secondBodyRotation,bodies.colliders[second].position.xyz);
  var axes:array<vec3f,6>;
  for(var coordinate=0u;coordinate<3u;coordinate++){
   var unit=vec3f(0);unit[coordinate]=1.0;axes[coordinate]=rotate(firstRotation,unit);axes[coordinate+3u]=rotate(secondRotation,unit);
  }
  var separation= -1e30;var normal=vec3f(1,0,0);
  for(var index=0u;index<15u;index++){
   var direction=vec3f(0);
   if(index<6u){direction=axes[index];}else{let edge=index-6u;direction=cross(axes[edge/3u],axes[3u+edge%3u]);}
   let magnitude=length(direction);if(magnitude<1e-7){continue;}direction/=magnitude;
   var firstExtent=0.0;var secondExtent=0.0;
   for(var coordinate=0u;coordinate<3u;coordinate++){
    firstExtent+=abs(dot(direction,axes[coordinate]))*firstShape[coordinate];
    secondExtent+=abs(dot(direction,axes[coordinate+3u]))*secondShape[coordinate];
   }
   let projection=dot(firstCenter-secondCenter,direction);let gap=abs(projection)-firstExtent-secondExtent;
   if(gap>separation){separation=gap;normal=direction*select(-1.0,1.0,projection>=0.0);}
  }
  // The largest separating-axis gap is a conservative Euclidean distance bound.
  var bounds:ContinuousDistance;bounds.complete=1u;bounds.distance=max(0.0,separation);bounds.normal=normal;
  bounds.point=(continuousSupport(first,-normal,time)+continuousSupport(second,normal,time))*0.5;return bounds;
 }
 if((firstShape.w==0.0&&secondShape.w==1.0)||(firstShape.w==1.0&&secondShape.w==0.0)){
  let sphere=select(second,first,firstShape.w==0.0);let box=select(first,second,firstShape.w==0.0);
  let sphereBody=colliderBody(sphere);let boxBody=colliderBody(box);
  let sphereRotation=continuousRotation(orientations[sphereBody],continuousAngular(sphereBody),time);
  let boxBodyRotation=continuousRotation(orientations[boxBody],continuousAngular(boxBody),time);
  let boxRotation=multiplyRotation(boxBodyRotation,bodies.colliders[box].orientation);
  let center=positions[sphereBody].xyz+continuousVelocity(sphereBody)*time+rotate(sphereRotation,bodies.colliders[sphere].position.xyz);
  let boxCenter=positions[boxBody].xyz+continuousVelocity(boxBody)*time+rotate(boxBodyRotation,bodies.colliders[box].position.xyz);
  let localCenter=rotate(vec4f(-boxRotation.xyz,boxRotation.w),center-boxCenter);
  let closest=boxCenter+rotate(boxRotation,clamp(localCenter,-bodies.colliders[box].shape.xyz,bodies.colliders[box].shape.xyz));
  let offset=center-closest;let magnitude=length(offset);let radius=bodies.colliders[sphere].shape.x;
  var exact:ContinuousDistance;exact.complete=1u;exact.distance=max(0.0,magnitude-radius);
  let normal=offset/max(magnitude,1e-20);exact.normal=select(-normal,normal,firstShape.w==0.0);
  exact.point=(closest+center-normal*radius)*0.5;return exact;
 }
 let scale=max(1e-12,min(contactFeatureScale(first,-1),contactFeatureScale(second,-1)));
 let normalizedTolerance=tolerance/scale;
 var result:ContinuousDistance;
 var simplex:array<SupportVertex,4>;var count=1u;
 var direction=colliderPosition(second)-colliderPosition(first);
 if(length(direction)<1e-12){direction=vec3f(1,0,0);}
 simplex[0]=continuousVertex(first,second,direction,time,scale);
 var closest=simplex[0].difference;var witnessFirst=simplex[0].first;var witnessSecond=simplex[0].second;
 for(var iteration=0u;iteration<64u;iteration++){
  let magnitude=length(closest);
  if(magnitude<=normalizedTolerance){result.distance=0.0;result.point=(witnessFirst+witnessSecond)*0.5;result.complete=1u;return result;}
  let normal=closest/magnitude;
  let vertex=continuousVertex(first,second,-normal,time,scale);
  let lower=dot(normal,vertex.difference);
  if(magnitude-lower<=normalizedTolerance*0.25||(iteration>=8u&&lower>normalizedTolerance)){
   result.normal=normal;result.distance=max(0.0,lower)*scale;result.point=(witnessFirst+witnessSecond)*0.5;result.complete=1u;return result;
  }
  if(count>=4u){return result;}
  simplex[count]=vertex;count++;
  var best=1e30;var weights=vec4f(0);
  for(var corner=0u;corner<count;corner++){
   let squared=dot(simplex[corner].difference,simplex[corner].difference);
   if(squared<best){best=squared;weights=vec4f(0);weights[corner]=1.0;}
   for(var other=corner+1u;other<count;other++){
    let edge=simplex[other].difference-simplex[corner].difference;
    let fraction=clamp(-dot(simplex[corner].difference,edge)/max(dot(edge,edge),1e-30),0.0,1.0);
    let point=simplex[corner].difference+edge*fraction;let squaredEdge=dot(point,point);
    if(squaredEdge<best){best=squaredEdge;weights=vec4f(0);weights[corner]=1.0-fraction;weights[other]=fraction;}
    for(var third=other+1u;third<count;third++){
     let faceWeights=triangleWeights(vec3f(0),simplex[corner].difference,simplex[other].difference,simplex[third].difference);
     let point=faceWeights.x*simplex[corner].difference+faceWeights.y*simplex[other].difference+faceWeights.z*simplex[third].difference;
     let squaredFace=dot(point,point);
     if(squaredFace<best){best=squaredFace;weights=vec4f(0);weights[corner]=faceWeights.x;weights[other]=faceWeights.y;weights[third]=faceWeights.z;}
    }
   }
  }
  if(count==4u){
   let origin=simplex[0].difference;let firstEdge=simplex[1].difference-origin;let secondEdge=simplex[2].difference-origin;let thirdEdge=simplex[3].difference-origin;
   let determinant=dot(firstEdge,cross(secondEdge,thirdEdge));
   if(abs(determinant)>1e-25){
    let coordinates=vec3f(dot(-origin,cross(secondEdge,thirdEdge)),dot(firstEdge,cross(-origin,thirdEdge)),dot(firstEdge,cross(secondEdge,-origin)))/determinant;
    if(all(coordinates>=vec3f(0))&&coordinates.x+coordinates.y+coordinates.z<=1.0){
     let weights=vec4f(1.0-coordinates.x-coordinates.y-coordinates.z,coordinates);
     var firstPoint=vec3f(0);var secondPoint=vec3f(0);
     for(var corner=0u;corner<4u;corner++){firstPoint+=simplex[corner].first*weights[corner];secondPoint+=simplex[corner].second*weights[corner];}
     result.complete=1u;result.distance=0.0;result.point=(firstPoint+secondPoint)*0.5;return result;
    }
   }
  }
  closest=vec3f(0);witnessFirst=vec3f(0);witnessSecond=vec3f(0);var retained=0u;
  for(var corner=0u;corner<count;corner++){
   closest+=simplex[corner].difference*weights[corner];witnessFirst+=simplex[corner].first*weights[corner];witnessSecond+=simplex[corner].second*weights[corner];
   if(weights[corner]>0.0){simplex[retained]=simplex[corner];retained++;}
  }
  count=retained;
 }
 return result;
}
fn continuousRadius(collider:u32)->f32 {
 let shape=bodies.colliders[collider].shape;var radius=length(shape.xyz);
 if(shape.w==0.0){radius=shape.x;}
 if(shape.w==4.0){radius=max(shape.x,shape.y)+shape.z*0.5;}
 if(shape.w==5.0){radius=length(vec2f(max(shape.x,shape.y),shape.z*0.5));}
 return radius+length(bodies.colliders[collider].position.xyz);
}
@compute @workgroup_size(64) fn saveConvexContinuous(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=BODY_COUNT){return;}
 continuousWork.previousPositions[body]=positions[body];continuousWork.previousOrientations[body]=orientations[body];continuousStatus[body]=vec4u(0);
}
@compute @workgroup_size(64) fn prepareConvexContinuous(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=BODY_COUNT){return;}
 continuousWork.finalPositions[body]=positions[body];continuousWork.finalOrientations[body]=orientations[body];
 // Preserve discrete positional recovery while replaying the accepted velocity trajectory.
 positions[body]=vec4f(positions[body].xyz-continuousVelocity(body)*settings.gravity.w,positions[body].w);
 orientations[body]=continuousWork.previousOrientations[body];
 if(body==0u){continuousWork.remaining=settings.gravity.w;continuousWork.finished=0u;continuousWork.peakTests=0u;continuousWork.rounds=0u;continuousWork.lastPair=vec4u(0xffffffffu);}
}
@compute @workgroup_size(64) fn boundContinuousQueue(@builtin(global_invocation_id) invocation:vec3u){
 let collider=invocation.x;if(collider>=${r}u){return;}
 var bounds:ContinuousBounds;bounds.lower=vec4f(3.4e38);bounds.upper=vec4f(3.4e38);
 if(collider<COLLIDER_COUNT){
  let body=colliderBody(collider);let start=positions[body].xyz;
  let end=start+continuousVelocity(body)*continuousWork.remaining;let radius=vec3f(continuousRadius(collider));
  bounds.lower=vec4f(min(start,end)-radius,bitcast<f32>(collider));bounds.upper=vec4f(max(start,end)+radius,0);
 }
 continuousWork.bounds[collider]=bounds;
}
@compute @workgroup_size(1) fn resetContinuousQueue(){
 atomicStore(&continuousDispatch[0],0u);atomicStore(&continuousDispatch[1],1u);atomicStore(&continuousDispatch[2],1u);
 atomicStore(&continuousWork.count,0u);atomicStore(&continuousWork.overflow,0u);atomicStore(&continuousWork.tests,0u);
 var lower=vec3f(3.4e38);var upper=vec3f(-3.4e38);
 for(var index=0u;index<COLLIDER_COUNT;index++){
  let bounds=continuousWork.bounds[index];let center=bounds.lower.xyz*0.5+bounds.upper.xyz*0.5;
  lower=min(lower,center);upper=max(upper,center);
 }
 let extent=upper-lower;var coordinate=0u;
 if(extent.y>extent.x){coordinate=1u;}if(extent.z>extent[coordinate]){coordinate=2u;}continuousWork.axis=coordinate;
}
${Array.from({length:Math.log2(r)},(e,t)=>{let n=2**(t+1);return Array.from({length:t+1},(e,i)=>{let a=2**(t-i);return`@compute @workgroup_size(64) fn sortContinuous${n}_${a}(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x;let partner=index^${a}u;if(index>=${r}u||partner<=index){return;}
 let first=continuousWork.bounds[index];let second=continuousWork.bounds[partner];let coordinate=continuousWork.axis;
 let greater=first.lower[coordinate]>second.lower[coordinate]||(first.lower[coordinate]==second.lower[coordinate]&&bitcast<u32>(first.lower.w)>bitcast<u32>(second.lower.w));
 if(greater==((index&${n}u)==0u)){continuousWork.bounds[index]=second;continuousWork.bounds[partner]=first;}
}`}).join(`
`)}).join(`
`)}
@compute @workgroup_size(64) fn buildContinuousQueue(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x;if(index>=COLLIDER_COUNT||continuousWork.finished!=0u){return;}
 let firstBounds=continuousWork.bounds[index];let originalFirst=bitcast<u32>(firstBounds.lower.w);
 for(var other=index+1u;other<COLLIDER_COUNT;other++){
  let secondBounds=continuousWork.bounds[other];
  if(secondBounds.lower[continuousWork.axis]>firstBounds.upper[continuousWork.axis]){break;}
  atomicAdd(&continuousWork.tests,1u);
  let originalSecond=bitcast<u32>(secondBounds.lower.w);let first=min(originalFirst,originalSecond);let second=max(originalFirst,originalSecond);
  let firstBody=colliderBody(first);let secondBody=colliderBody(second);
  if(firstBody==secondBody||(continuousSelection[firstBody]==0u&&continuousSelection[secondBody]==0u)||bodies.colliders[first].material.w!=0.0||bodies.colliders[second].material.w!=0.0||excludes(first,second)||excludes(second,first)){continue;}
  if(any(firstBounds.lower.xyz>secondBounds.upper.xyz)||any(secondBounds.lower.xyz>firstBounds.upper.xyz)){continue;}
  let slot=atomicAdd(&continuousWork.count,1u);
  if(slot>=CONTINUOUS_CAPACITY){atomicStore(&continuousWork.overflow,1u);continue;}
  continuousWork.candidates[slot].colliders=vec4u(first,second,0,0);
  atomicMax(&continuousDispatch[0],slot/64u+1u);
 }
}
// Lower bound on the fixed-plane gap rate over every material point.
// Including non-supporting box corners keeps the bound valid through feature changes.
fn continuousSupportRate(collider:u32,direction:vec3f,normal:vec3f,time:f32)->f32 {
 let body=colliderBody(collider);let angular=continuousAngular(body);
 let rotation=continuousRotation(orientations[body],angular,time);
 let colliderOrientation=multiplyRotation(rotation,bodies.colliders[collider].orientation);
 let offset=rotate(rotation,bodies.colliders[collider].position.xyz);
 let base=dot(continuousVelocity(body)+cross(angular,offset),normal);
 let shape=bodies.colliders[collider].shape;
 if(shape.w==0.0){return base;}
 if(shape.w==1.0){
  let coefficients=rotate(vec4f(-colliderOrientation.xyz,colliderOrientation.w),cross(normal,angular));
  let rate=base-dot(abs(coefficients),shape.xyz);
  return rate;
 }
 return dot(continuousVelocity(body),normal)-length(angular)*continuousRadius(collider);
}
fn continuousQuadraticLimit(available:f32,rate:f32,curvature:f32)->f32 {
 if(available<=0.0){return 0.0;}
 if(curvature>1e-20){let root=sqrt(rate*rate+2.0*curvature*available);return select(2.0*available/(root-rate),(root+rate)/curvature,rate>=0.0);}
 if(rate<0.0){return available/(-rate);}return 1e30;
}
fn continuousAdvance(first:u32,second:u32,normal:vec3f,time:f32,margin:f32)->f32 {
 let firstBody=colliderBody(first);let secondBody=colliderBody(second);
 let firstRadius=select(continuousRadius(first),length(bodies.colliders[first].position.xyz),bodies.colliders[first].shape.w==0.0);
 let secondRadius=select(continuousRadius(second),length(bodies.colliders[second].position.xyz),bodies.colliders[second].shape.w==0.0);
 let curvature=dot(continuousAngular(firstBody),continuousAngular(firstBody))*firstRadius+dot(continuousAngular(secondBody),continuousAngular(secondBody))*secondRadius;
 if(bodies.colliders[first].shape.w==1.0||bodies.colliders[second].shape.w==1.0){
  let box=select(second,first,bodies.colliders[first].shape.w==1.0);let other=select(first,second,box==first);
  let planeNormal=select(-normal,normal,box==first);let body=colliderBody(box);
  let rotation=continuousRotation(orientations[body],continuousAngular(body),time);
  let colliderOrientation=multiplyRotation(rotation,bodies.colliders[box].orientation);
  let center=positions[body].xyz+continuousVelocity(body)*time+rotate(rotation,bodies.colliders[box].position.xyz);
  let otherPoint=continuousSupport(other,planeNormal,time);
  let otherRate=continuousSupportRate(other,planeNormal,-planeNormal,time);
  var limit=1e30;
  // Each corner carries its own initial gap and rate. Taking their minimum stays
  // conservative through face changes without combining one corner's small gap
  // with a different, distant corner's worst angular velocity.
  for(var corner=0u;corner<8u;corner++){
   let signs=vec3f(select(-1.0,1.0,(corner&1u)!=0u),select(-1.0,1.0,(corner&2u)!=0u),select(-1.0,1.0,(corner&4u)!=0u));
   let point=center+rotate(colliderOrientation,signs*bodies.colliders[box].shape.xyz);
   let gap=dot(point-otherPoint,planeNormal)-margin;
   let rate=dot(continuousPointVelocity(body,point,time),planeNormal)+otherRate;
   limit=min(limit,continuousQuadraticLimit(gap,rate,curvature));
  }
  return limit;
 }
 let gap=dot(continuousSupport(first,-normal,time)-continuousSupport(second,normal,time),normal)-margin;
 let rate=continuousSupportRate(first,-normal,normal,time)+continuousSupportRate(second,normal,-normal,time);
 return continuousQuadraticLimit(gap,rate,curvature);
}
@compute @workgroup_size(64) fn findContinuousImpacts(@builtin(global_invocation_id) invocation:vec3u){
 let slot=invocation.x;if(slot>=min(atomicLoad(&continuousWork.count),CONTINUOUS_CAPACITY)||continuousWork.finished!=0u){return;}
 let pair=continuousWork.candidates[slot].colliders.xy;let first=pair.x;let second=pair.y;
 let firstBody=colliderBody(first);let secondBody=colliderBody(second);
 let relative=continuousVelocity(firstBody)-continuousVelocity(secondBody);
 // A centered sphere is rotationally invariant; spin alone must not inflate TOI work.
 let firstAngularRadius=select(continuousRadius(first),length(bodies.colliders[first].position.xyz),bodies.colliders[first].shape.w==0.0);
 let secondAngularRadius=select(continuousRadius(second),length(bodies.colliders[second].position.xyz),bodies.colliders[second].shape.w==0.0);
 let angularBound=length(continuousAngular(firstBody))*firstAngularRadius+length(continuousAngular(secondBody))*secondAngularRadius;
 let coordinate=max(length(positions[firstBody].xyz),length(positions[secondBody].xyz));
 let tolerance=max(max(1e-7,coordinate*8e-7),min(1e-5,min(contactFeatureScale(first,-1),contactFeatureScale(second,-1))*1e-4));
 let contactEnvelope=tolerance*8.0;
 var time=0.0;var lastNormal=vec3f(0);var complete=false;var leavingContact=false;var exitNormal=vec3f(0);
 for(var iteration=0u;iteration<128u;iteration++){
  var distance=continuousDistance(first,second,time,tolerance);
  if(time==0.0&&length(distance.normal)<0.5&&all(continuousWork.lastPair.xy==pair)){
   // The immediately preceding impulse owns a qualified plane at this unchanged pose.
   distance.normal=continuousWork.lastNormal.xyz;
  }
  if(distance.complete==0u){break;}
  if(time==0.0&&distance.distance<=contactEnvelope){
   // A fresh closing contact can be caused by another simultaneous impact.
   let normal=distance.normal;var closing=false;
   // A different impact may have driven an initially touching generic simplex closed.
   // Without a qualified plane, never silently call that pair separating.
   if(length(normal)<0.5&&continuousWork.rounds>0u){break;}
   if(length(normal)>0.5){closing=dot(pointVelocity(firstBody,distance.point)-pointVelocity(secondBody,distance.point),normal)< -1e-5;}
   if(closing){lastNormal=normal;}else{
    // Fixed-orientation separating convex trajectories cannot re-enter until another impact.
    if(angularBound<=1e-8){complete=true;break;}
    leavingContact=true;exitNormal=normal;
   }
  }
  if(leavingContact){
   if(length(distance.normal)>0.5){
    // Refresh the separating plane as the obstacle rotates. An old plane can cut
    // through disjoint shapes and must not be mistaken for actual penetration.
    exitNormal=distance.normal;
    let speed=dot(continuousPointVelocity(firstBody,distance.point,time)-continuousPointVelocity(secondBody,distance.point,time),exitNormal);
    if(time>0.0&&distance.distance<=contactEnvelope&&speed< -1e-5){
     continuousWork.candidates[slot].colliders.z=1u;
     continuousWork.candidates[slot].point=vec4f(distance.point,time);
     continuousWork.candidates[slot].normal=vec4f(exitNormal,contactEnvelope);complete=true;break;
    }
   }
   if(distance.distance>contactEnvelope){leavingContact=false;}else{
    // Bound fixed-plane curvature rather than sampling at velocity-sized intervals.
    // Every support-point trajectory stays above this quadratic lower envelope.
    var increment=contactEnvelope*0.5/max(length(relative)+angularBound,1e-20);
    if(length(exitNormal)>0.5){
     increment=continuousAdvance(first,second,exitNormal,time,-contactEnvelope);
     if(increment<=0.0){break;}
    }
    if(time+increment>=continuousWork.remaining){
     // The entire remaining interval is certified within the contact envelope.
     complete=true;break;
    }
    time+=increment;continue;
   }
  }
  if(distance.distance<=contactEnvelope){
   continuousWork.candidates[slot].colliders.z=1u;
   continuousWork.candidates[slot].point=vec4f(distance.point,time);
   continuousWork.candidates[slot].normal=vec4f(lastNormal,contactEnvelope);complete=true;break;
  }
  lastNormal=distance.normal;
  let increment=continuousAdvance(first,second,distance.normal,time,contactEnvelope*0.5);
  if(time+increment>continuousWork.remaining){complete=true;break;}
  if(increment<=max(1e-12,continuousWork.remaining*1e-8)){break;}
  time+=increment;
 }
 if(!complete){continuousWork.candidates[slot].colliders.z=2u;}
}
fn continuousBoxShell(collider:u32,point:vec3f,tolerance:f32)->bool {
 return all(abs(colliderLocal(collider,point-colliderPosition(collider)))<=bodies.colliders[collider].shape.xyz+vec3f(tolerance));
}
fn continuousImpactPoint(first:u32,second:u32,point:vec3f,normal:vec3f,queryTolerance:f32)->vec4f {
 if(bodies.colliders[first].shape.w!=1.0||bodies.colliders[second].shape.w!=1.0){return vec4f(point,1);}
 let tolerance=max(queryTolerance*2.0,max(1e-5,max(length(colliderPosition(first)),length(colliderPosition(second)))*2e-6));
 var reference=first;var faceAxis=0u;var maximumAlignment=0.0;
 for(var side=0u;side<2u;side++){
  let collider=select(first,second,side==1u);
  for(var coordinate=0u;coordinate<3u;coordinate++){
   let alignment=abs(dot(axis(collider,coordinate),normal));
   if(alignment>maximumAlignment){maximumAlignment=alignment;reference=collider;faceAxis=coordinate;}
  }
 }
 if(maximumAlignment>0.99999){
  // Preserve the exact authored center when an entire support face is contained.
  // Averaging translated world corners can otherwise create a tiny artificial torque.
  var contained=vec4f(0);var smallestArea=1e30;
  for(var side=0u;side<2u;side++){
   let collider=select(first,second,side==1u);let other=select(second,first,side==1u);
   let direction=select(-normal,normal,side==1u);
   for(var coordinate=0u;coordinate<3u;coordinate++){
    let faceDirection=axis(collider,coordinate);if(abs(dot(faceDirection,direction))<0.99999){continue;}
    let faceCenter=colliderPosition(collider)+faceDirection*bodies.colliders[collider].shape[coordinate]*select(-1.0,1.0,dot(faceDirection,direction)>=0.0);
    let firstTangent=axis(collider,(coordinate+1u)%3u)*bodies.colliders[collider].shape[(coordinate+1u)%3u];
    let secondTangent=axis(collider,(coordinate+2u)%3u)*bodies.colliders[collider].shape[(coordinate+2u)%3u];
    let area=length(firstTangent)*length(secondTangent);
    if(area<smallestArea&&continuousBoxShell(other,faceCenter-firstTangent-secondTangent,tolerance)&&continuousBoxShell(other,faceCenter+firstTangent-secondTangent,tolerance)&&continuousBoxShell(other,faceCenter+firstTangent+secondTangent,tolerance)&&continuousBoxShell(other,faceCenter-firstTangent+secondTangent,tolerance)){
     contained=vec4f(faceCenter,1);smallestArea=area;
    }
   }
  }
  if(contained.w>0.0){return contained;}
  let incident=select(first,second,reference==first);
  let direction=select(-normal,normal,reference==second);
  let referenceNormal=axis(reference,faceAxis)*select(-1.0,1.0,dot(axis(reference,faceAxis),direction)>=0.0);
  let referenceCenter=colliderPosition(reference)+referenceNormal*bodies.colliders[reference].shape[faceAxis];
  let contactPatch=clipBoxContact(reference,incident,faceAxis,referenceNormal,tolerance);
  var total=vec3f(0);var count=0u;
  for(var index=0u;index<contactPatch.count;index++){
   let separation=dot(referenceCenter-contactPatch.points[index],referenceNormal);
   if(abs(separation)<=tolerance*4.0){total+=contactPatch.points[index]+referenceNormal*separation*0.5;count++;}
  }
  if(count>0u){
   let centroid=total/f32(count);
   if(continuousBoxShell(first,centroid,tolerance*4.0)&&continuousBoxShell(second,centroid,tolerance*4.0)){return vec4f(centroid,1);}
  }
  // No valid clipped witness is a failed query, never permission to use an off-surface point.
  return vec4f(0);
 }
 // Edge/edge SAT axes use closest points on the actual supporting finite segments.
 var firstAxis=0u;var secondAxis=0u;var maximumCrossAlignment=0.0;
 for(var horizontal=0u;horizontal<3u;horizontal++){
  for(var vertical=0u;vertical<3u;vertical++){
   let direction=cross(axis(first,horizontal),axis(second,vertical));let magnitude=length(direction);
   if(magnitude>1e-7){let alignment=abs(dot(direction/magnitude,normal));if(alignment>maximumCrossAlignment){maximumCrossAlignment=alignment;firstAxis=horizontal;secondAxis=vertical;}}
  }
 }
 if(maximumCrossAlignment<0.99999){return vec4f(0);}
 let firstDirection=axis(first,firstAxis);let secondDirection=axis(second,secondAxis);
 var firstCenter=continuousSupport(first,-normal,0.0);var secondCenter=continuousSupport(second,normal,0.0);
 firstCenter-=firstDirection*dot(firstCenter-colliderPosition(first),firstDirection);
 secondCenter-=secondDirection*dot(secondCenter-colliderPosition(second),secondDirection);
 let delta=firstCenter-secondCenter;let alignment=dot(firstDirection,secondDirection);let denominator=1.0-alignment*alignment;
 if(denominator<=1e-12){return vec4f(0);}
 var firstDistance=clamp((alignment*dot(secondDirection,delta)-dot(firstDirection,delta))/denominator,-bodies.colliders[first].shape[firstAxis],bodies.colliders[first].shape[firstAxis]);
 let secondDistance=clamp(dot(secondDirection,delta)+alignment*firstDistance,-bodies.colliders[second].shape[secondAxis],bodies.colliders[second].shape[secondAxis]);
 firstDistance=clamp(alignment*secondDistance-dot(firstDirection,delta),-bodies.colliders[first].shape[firstAxis],bodies.colliders[first].shape[firstAxis]);
 let witness=(firstCenter+firstDirection*firstDistance+secondCenter+secondDirection*secondDistance)*0.5;
 if(continuousBoxShell(first,witness,tolerance*4.0)&&continuousBoxShell(second,witness,tolerance*4.0)){return vec4f(witness,1);}
 return vec4f(0);
}
@compute @workgroup_size(1) fn resolveConvexContinuous(){
 if(continuousWork.finished!=0u){return;}
 continuousWork.peakTests=max(continuousWork.peakTests,atomicLoad(&continuousWork.tests));continuousWork.rounds++;
 continuousStatus[0].w=max(continuousStatus[0].w,atomicLoad(&continuousWork.count));
 if(atomicLoad(&continuousWork.overflow)!=0u){continuousStatus[0].x=1u;continuousWork.finished=1u;return;}
 var nearest=continuousWork.remaining;var selected=0xffffffffu;
 // Deterministic ownership even though queue reservations are parallel.
 var selectedPair=vec2u(0xffffffffu);
 for(var slot=0u;slot<min(atomicLoad(&continuousWork.count),CONTINUOUS_CAPACITY);slot++){
  let candidate=continuousWork.candidates[slot];
  if(candidate.colliders.z==2u){continuousStatus[0].x=1u;continuousWork.finished=1u;return;}
  let pair=candidate.colliders.xy;
  let precedes=pair.x<selectedPair.x||(pair.x==selectedPair.x&&pair.y<selectedPair.y);
  if(candidate.colliders.z==1u&&(candidate.point.w<nearest||(candidate.point.w==nearest&&precedes))){nearest=candidate.point.w;selected=slot;selectedPair=pair;}
 }
 if(selected!=0xffffffffu&&continuousStatus[0].z>=${t}u){continuousStatus[0].x=1u;continuousWork.finished=1u;return;}
 if(selected!=0xffffffffu){continuousStatus[0].z++;}
 for(var body=0u;body<BODY_COUNT;body++){
  positions[body]=vec4f(positions[body].xyz+continuousVelocity(body)*nearest,positions[body].w);
  orientations[body]=continuousRotation(orientations[body],continuousAngular(body),nearest);
 }
 continuousWork.remaining-=nearest;
 if(selected==0xffffffffu){continuousWork.finished=1u;return;}
 let candidate=continuousWork.candidates[selected];let firstCollider=candidate.colliders.x;let secondCollider=candidate.colliders.y;
 let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);let normal=candidate.normal.xyz;let witness=continuousImpactPoint(firstCollider,secondCollider,candidate.point.xyz,normal,candidate.normal.w);
 if(witness.w==0.0){continuousStatus[0].x=1u;continuousWork.finished=1u;return;}
 let point=witness.xyz;
 let closing=dot(pointVelocity(first,point)-pointVelocity(second,point),normal);
 let response=effectiveMass(first,second,point,normal);
 if(response<=1e-20||length(normal)<0.5){continuousStatus[0].x=1u;continuousWork.finished=1u;return;}
 let restitution=select(0.0,combineMaterial(bodies.colliders[firstCollider].material.x,bodies.colliders[secondCollider].material.x,bodies.colliders[firstCollider].policies.x,bodies.colliders[secondCollider].policies.x,false),-closing>settings.solver.z);
 var contact:Contact;contact.point=vec4f(point,0);contact.normal=vec4f(-normal,0);
 // Apply restitution once. Restoring its velocity target after friction can inject energy.
 contact.impulse.x=max(0.0,-closing)*(1.0+restitution)/response;
 let reboundImpulse=normal*contact.impulse.x;
 applyImpulse(first,point,reboundImpulse);applyImpulse(second,point,-reboundImpulse);
 for(var iteration=0u;iteration<16u;iteration++){
  let speed=dot(pointVelocity(first,point)-pointVelocity(second,point),normal);
  let normalIncrement=normal*(max(0.0,-speed)/response);
  contact.impulse.x+=length(normalIncrement);
  applyImpulse(first,point,normalIncrement);applyImpulse(second,point,-normalIncrement);
  let relative=pointVelocity(second,point)-pointVelocity(first,point);
  let tangent=solveFriction(firstCollider,secondCollider,contact,relative);
  var tangentIncrement=tangent-contact.tangent.xyz;
  // Minimize contact work along the candidate increment; never accept positive friction work.
  let slope=dot(relative,tangentIncrement);
  let curvature=dot(tangentIncrement,impulseResponse(first,second,point,tangentIncrement));
  if(slope>=0.0){tangentIncrement=vec3f(0);}else if(curvature>0.0){tangentIncrement*=min(1.0,-slope/curvature);}
  contact.tangent=vec4f(contact.tangent.xyz+tangentIncrement,0);
  applyImpulse(first,point,-tangentIncrement);applyImpulse(second,point,tangentIncrement);
  if(all(normalIncrement==vec3f(0))&&all(tangentIncrement==vec3f(0))){break;}
 }
 let residual=dot(pointVelocity(first,point)-pointVelocity(second,point),normal);
 if(residual<0.0){
  // This only increases the normal impulse, so the retained tangent stays inside its friction cone.
  let correction=normal*(-residual/response);
  applyImpulse(first,point,correction);applyImpulse(second,point,-correction);
 }
 if(dynamic(first)){sleepStates[first]=vec4f(0);}
 if(dynamic(second)){sleepStates[second]=vec4f(0);}
 continuousWork.lastPair=vec4u(firstCollider,secondCollider,0,0);continuousWork.lastNormal=vec4f(normal,0);
 continuousStatus[first].y++;continuousStatus[second].y++;
}
@compute @workgroup_size(64) fn checkConvexContinuous(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=BODY_COUNT){return;}
 if(body==0u&&continuousWork.finished==0u&&continuousWork.remaining>1e-9){continuousStatus[0].x=1u;}
 // CCD must not perturb unrelated discrete contacts, kinematic targets or torque-free integration.
 if(continuousStatus[body].y==0u||!dynamic(body)){
  positions[body]=continuousWork.finalPositions[body];orientations[body]=continuousWork.finalOrientations[body];
 }
}
`}function Pt(t,n,r,i,a,o,s,c,l=!1,u=0,d=i,f=!1,p=!1){if(u)return Ft(t,n,f?r:r+Mt,i,a,o,s,c,u,d,p);let m=c(`continuous-previous`,i*16),h=c(`continuous-selection`,a),g=c(`continuous-status`,i*16),_=[{name:`continuousPrevious`,buffer:m,location:12},{name:`continuousSelection`,buffer:h,location:13},{name:`continuousStatus`,buffer:g,location:14}].map(r=>({...r,resource:t.importBuffer({id:`${n}-${r.name}`,byteLength:r.buffer.byteLength,usage:e.STORAGE},r.buffer)})),v=r+jt+`
@group(0) @binding(12) var<storage,read_write> continuousPrevious:array<vec4f>;
@group(0) @binding(13) var<storage,read> continuousSelection:array<u32>;
@group(0) @binding(14) var<storage,read_write> continuousStatus:array<vec4u>;
@compute @workgroup_size(64) fn saveContinuous(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=BODY_COUNT){return;}continuousPrevious[body]=positions[body];continuousStatus[body]=vec4u(0);
}
@compute @workgroup_size(64) fn resolveContinuous(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=BODY_COUNT||continuousSelection[body]==0u){return;}
 let movingCollider=continuousSelection[body]-1u;let radius=bodies.colliders[movingCollider].shape.x;
 let tolerance=max(1e-8,radius*1e-5);
 var position=continuousPrevious[body].xyz;var motion=positions[body].xyz-position;var velocity=velocities[body].xyz;var remaining=settings.gravity.w;
 for(var impact=0u;impact<=${o}u;impact++){
  let magnitude=length(motion);if(magnitude<=1e-8){positions[body]=vec4f(position,positions[body].w);velocities[body]=vec4f(velocity,velocities[body].w);return;}
  var nearest=magnitude;var hitCollider=0xffffffffu;var hitNormal=vec3f(0);
  for(var collider=0u;collider<COLLIDER_COUNT;collider++){
   if(bodies.bodies[colliderBody(collider)].motion.x!=0.0||bodies.colliders[collider].material.w!=0.0||excludes(movingCollider,collider)||excludes(collider,movingCollider)){continue;}
   // Initial penetration belongs to the discrete solver; still sweep other obstacles.
   let initialOrigin=colliderLocal(collider,continuousPrevious[body].xyz-colliderPosition(collider));
   let initialSurface=closestSurface(collider,initialOrigin);
   if(initialSurface.complete==0u){continuousStatus[body].x=1u;return;}
   if(initialSurface.distance<radius-tolerance){continue;}
   let origin=colliderLocal(collider,position-colliderPosition(collider));let direction=colliderLocal(collider,motion/magnitude);
   let result=sweepSphere(collider,origin,direction,magnitude,radius,true);
   if(result.complete==0u){continuousStatus[body].x=1u;return;}
   if(result.hit==0u){continue;}
   let normal=rotate(colliderRotation(collider),result.normal);
   // Touching and separating bodies must not repeatedly collide at time zero.
   if(result.distance<=tolerance&&dot(motion,normal)>=0.0&&length(normal)>0.5){continue;}
   if(length(normal)<0.5){continuousStatus[body].x=1u;return;}
   if(result.distance<=nearest){nearest=result.distance;hitCollider=collider;hitNormal=normal;}
  }
  if(hitCollider==0xffffffffu){positions[body]=vec4f(position+motion,positions[body].w);velocities[body]=vec4f(velocity,velocities[body].w);return;}
  if(impact==${o}u){continuousStatus[body].x=1u;return;}
  position+=motion*(nearest/magnitude)+hitNormal*tolerance;
  remaining*=max(0.0,1.0-nearest/magnitude);
  let closing=dot(velocity,hitNormal);
  let restitution=select(0.0,combineMaterial(bodies.colliders[movingCollider].material.x,bodies.colliders[hitCollider].material.x,bodies.colliders[movingCollider].policies.x,bodies.colliders[hitCollider].policies.x,false),-closing>settings.solver.z);
  if(closing<0.0){velocity-=hitNormal*closing*(1.0+restitution);}
  continuousStatus[body].y++;
  motion=velocity*remaining;
  if(remaining<=1e-8){positions[body]=vec4f(position,positions[body].w);velocities[body]=vec4f(velocity,velocities[body].w);return;}
 }
 // The complete step is rejected by the transactional wrapper when the impact budget ends.
 continuousStatus[body].x=1u;
}
`,y=(e,r)=>{let a=[...s,..._].filter(e=>r.includes(e.name)),o={id:`${n}-${e}`,source:v,entryPoint:e,shaderLayout:{bindings:a.map(e=>{let t={name:e.name,location:e.location,group:0};return e.name===`settings`?{...t,type:`uniform`}:{...t,type:[`bodies`,`continuousSelection`].includes(e.name)?`read-only-storage`:`storage`}})},bindings:Object.fromEntries(a.map(e=>[e.name,e.buffer]))},c=e=>({encode:({computePass:t})=>{e.kernel.dispatch(t,{bindings:e.bindings,x:Math.ceil(i/64)})},destroy:()=>e.kernel.destroy()});t.addComputePass({id:o.id,resources:a.map(e=>({buffer:e.resource,usage:e.name===`settings`?`uniform`:[`bodies`,`continuousSelection`].includes(e.name)?`storage-read`:`storage-read-write`})),compile:()=>c(K(t.device,o)),compileAsync:async()=>c(await q(t.device,o))})};return y(`saveContinuous`,[`positions`,`continuousPrevious`,`continuousStatus`]),{status:{buffer:g,resource:_[2].resource},finish:()=>y(`resolveContinuous`,[`settings`,`positions`,`orientations`,`velocities`,`bodies`,`continuousPrevious`,`continuousSelection`,`continuousStatus`,...l?[`targets`]:[]])}}function Ft(t,n,r,i,a,o,s,c,l,u,d){let f=2**Math.ceil(Math.log2(Math.max(1,u))),p=[{name:`continuousSelection`,buffer:c(`continuous-selection`,a),location:13},{name:`continuousStatus`,buffer:c(`continuous-status`,i*16),location:14},{name:`continuousWork`,buffer:c(`continuous-work`,64+f*32+i*64+l*48),location:15},{name:`continuousDispatch`,buffer:c(`continuous-dispatch`,16),location:16}].map(r=>({...r,resource:t.importBuffer({id:`${n}-${r.name}`,byteLength:r.buffer.byteLength,usage:e.STORAGE|(r.name===`continuousDispatch`?e.INDIRECT:0)},r.buffer)})),m=r+`
@group(0) @binding(13) var<storage,read> continuousSelection:array<u32>;
@group(0) @binding(14) var<storage,read_write> continuousStatus:array<vec4u>;
`+Nt(l,o,d,f),h=(e,r,a)=>{let c=[...s,...p].filter(e=>a.includes(e.name)),l={saveConvexContinuous:[`positions`,`orientations`,`continuousWork`,`continuousStatus`],prepareConvexContinuous:[`settings`,`positions`,`orientations`,`velocities`,`bodies`,`continuousWork`],boundContinuousQueue:[`positions`,`velocities`,`bodies`,`continuousWork`],resetContinuousQueue:[`continuousWork`,`continuousDispatch`],buildContinuousQueue:[`bodies`,`continuousSelection`,`continuousWork`,`continuousDispatch`],findContinuousImpacts:[`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`,`continuousWork`],resolveConvexContinuous:[`settings`,`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`,`sleepStates`,`continuousWork`,`continuousStatus`],checkConvexContinuous:[`positions`,`orientations`,`bodies`,`continuousWork`,`continuousStatus`]},u=e=>{let t=c.filter(t=>(l[e]??[`continuousWork`]).includes(t.name));return{id:`${n}-${e}`,source:m,entryPoint:e,shaderLayout:{bindings:t.map(e=>{let t={name:e.name,location:e.location,group:0};return e.name===`settings`?{...t,type:`uniform`}:{...t,type:[`bodies`,`continuousSelection`].includes(e.name)?`read-only-storage`:`storage`}})},bindings:Object.fromEntries(t.map(e=>[e.name,e.buffer]))}},d=t=>({encode:({computePass:n})=>{if(e===`resolve`){t[0].kernel.dispatch(n,{bindings:t[0].bindings,x:Math.ceil(i/64)});for(let e=0;e<=o;e++)for(let e=1;e<t.length-1;e++)r[e].entryPoint===`findContinuousImpacts`?t[e].kernel.dispatchIndirect(n,{bindings:t[e].bindings,indirectBuffer:p[3].buffer,indirectOffset:0}):t[e].kernel.dispatch(n,{bindings:t[e].bindings,x:r[e].groups});t[t.length-1].kernel.dispatch(n,{bindings:t[t.length-1].bindings,x:Math.ceil(i/64)})}else t[0].kernel.dispatch(n,{bindings:t[0].bindings,x:Math.ceil(i/64)})},destroy:()=>t.forEach(e=>e.kernel.destroy())});t.addComputePass({id:`${n}-${e}-convex-continuous`,description:e===`save`?`Checkpoint convex CCD trajectories.`:`Rebuild bounded swept queues, find TOIs in parallel and resolve impacts with exclusive ownership.`,resources:[...e===`resolve`?[{buffer:p[3].resource,usage:`indirect`}]:[],...c.map(e=>({buffer:e.resource,usage:e.name===`settings`?`uniform`:[`bodies`,`continuousSelection`].includes(e.name)?`storage-read`:`storage-read-write`}))],compile:()=>d(r.map(e=>K(t.device,u(e.entryPoint)))),compileAsync:async()=>d(await Promise.all(r.map(e=>q(t.device,u(e.entryPoint)))))})};return h(`save`,[{entryPoint:`saveConvexContinuous`,groups:Math.ceil(i/64)}],[`positions`,`orientations`,`continuousWork`,`continuousStatus`]),{status:{buffer:p[1].buffer,resource:p[1].resource},finish:()=>h(`resolve`,[{entryPoint:`prepareConvexContinuous`,groups:Math.ceil(i/64)},{entryPoint:`boundContinuousQueue`,groups:Math.ceil(f/64)},{entryPoint:`resetContinuousQueue`,groups:1},...Array.from({length:Math.log2(f)},(e,t)=>Array.from({length:t+1},(e,n)=>({entryPoint:`sortContinuous${2**(t+1)}_${2**(t-n)}`,groups:Math.ceil(f/64)}))).flat(),{entryPoint:`buildContinuousQueue`,groups:Math.ceil(u/64)},{entryPoint:`findContinuousImpacts`,groups:Math.ceil(l/64)},{entryPoint:`resolveConvexContinuous`,groups:1},{entryPoint:`checkConvexContinuous`,groups:1}],[`settings`,`positions`,`orientations`,`velocities`,`angularVelocities`,`sleepStates`,`bodies`,`continuousWork`,`continuousSelection`,`continuousStatus`,`continuousDispatch`])}}var Z=64,It=29;function Lt(t,n){let r=Math.max(1,Math.ceil(n.rowCount/Z)),i=n.source+Rt(n,r);function a(e,r,a,o){let s=[...new Map(a.map(e=>[e.name,e])).values()],c=s.map(({name:e,location:t,readOnly:n})=>({name:e,location:t,group:0,type:n?`read-only-storage`:`storage`})),l={id:`${n.id}-${e}`,entryPoint:e,source:i,shaderLayout:{bindings:c}},u=e=>({encode:({computePass:t,getBuffer:n})=>{for(let t of s)e.bindings[t.name]=n(t.resource);e.kernel.dispatch(t,{bindings:e.bindings,x:o})},destroy:()=>e.kernel.destroy()});t.addComputePass({id:l.id,description:r,resources:s.map(e=>({buffer:e.resource,usage:e.readOnly?`storage-read`:`storage-read-write`})),compile:()=>u(K(t.device,l)),compileAsync:async()=>u(await q(t.device,l))})}if(r===1){a(`publishEventTile`,`Publish ordered events in one workgroup.`,[...n.classify,...n.commit,...n.publish],1);return}let o={name:`eventWork`,location:It,resource:t.createTransientBuffer({id:`${n.id}-compaction`,usage:e.STORAGE,byteLength:(4+n.rowCount+r)*4})};a(`classifyEventTiles`,`Classify transitions and compact one tile per workgroup.`,[...n.classify,o],r),a(`reserveEventTiles`,`Reserve ordered ring positions from tile counts.`,[...n.commit,o],1),a(`publishEventTiles`,`Write retained event records and advance transition history.`,[...n.publish,o],r)}function Rt({ring:e,capacity:t,rowCount:n},r){return`
const EVENT_ROWS:u32=${n}u;
const EVENT_CAPACITY:u32=${t}u;
const EVENT_TILE_SIZE:u32=${Z}u;
var<workgroup> eventPrefix:array<u32,${Z}>;

// Each row emits at most two records, in the order chosen by its publisher.
fn scanEvents(lane:u32,count:u32)->u32{
 eventPrefix[lane]=count;
 workgroupBarrier();
 for(var stride=1u;stride<EVENT_TILE_SIZE;stride*=2u){
  var prior=0u;
  if(lane>=stride){prior=eventPrefix[lane-stride];}
  workgroupBarrier();
  eventPrefix[lane]+=prior;
  workgroupBarrier();
 }
 return eventPrefix[lane]-count;
}

// Reserve from the old sequence but keep only the newest records that fit the ring.
// x = base sequence, y = accepted count, z = step (zero for an uncommitted tick).
fn reserveEvents(total:u32)->vec3u{
 if(!eventCommit()){return vec3u(0);}
 if(${e}.step==0xffffffffu){${e}.saturated=1u;return vec3u(0);}
 let base=${e}.sequence;
 let accepted=min(total,0xffffffffu-base);
 if(accepted<total){${e}.saturated=1u;}
 ${e}.sequence=base+accepted;
 ${e}.step++;
 return vec3u(base,accepted,${e}.step);
}

fn retainedEventSequence(reservation:vec3u,offset:u32)->u32{
 if(offset>=reservation.y||reservation.y-offset>EVENT_CAPACITY){return 0u;}
 return reservation.x+offset+1u;
}

${r===1?`
var<workgroup> eventReservation:vec3u;
@compute @workgroup_size(${Z}) fn publishEventTile(
 @builtin(local_invocation_index) lane:u32
){
 var flags=0u;
 if(lane<EVENT_ROWS){flags=eventClassify(lane);}
 let offset=scanEvents(lane,eventCount(flags));
 if(lane==0u){eventReservation=reserveEvents(eventPrefix[EVENT_TILE_SIZE-1u]);}
 workgroupBarrier();
 if(lane<EVENT_ROWS&&eventReservation.z!=0u){eventPublish(lane,flags,offset,eventReservation);}
}
`:`
@group(0) @binding(${It}) var<storage,read_write> eventWork:array<u32>;
const EVENT_TILES:u32=${r}u;

@compute @workgroup_size(${Z}) fn classifyEventTiles(
 @builtin(global_invocation_id) invocation:vec3u,
 @builtin(local_invocation_index) lane:u32,
 @builtin(workgroup_id) tile:vec3u
){
 let row=invocation.x;
 var flags=0u;
 if(row<EVENT_ROWS){flags=eventClassify(row);}
 let offset=scanEvents(lane,eventCount(flags));
 // A 64-lane tile uses at most 128 records. Keep flags above the local offset.
 if(row<EVENT_ROWS){eventWork[4u+row]=offset|(flags<<8u);}
 if(lane==0u){eventWork[4u+EVENT_ROWS+tile.x]=eventPrefix[EVENT_TILE_SIZE-1u];}
}

@compute @workgroup_size(1) fn reserveEventTiles(){
 var total=0u;
 for(var tile=0u;tile<EVENT_TILES;tile++){
  let index=4u+EVENT_ROWS+tile;
  let count=eventWork[index];
  eventWork[index]=total;
  total+=count;
 }
 let reservation=reserveEvents(total);
 eventWork[0]=reservation.x;eventWork[1]=reservation.y;eventWork[2]=reservation.z;
}

@compute @workgroup_size(${Z}) fn publishEventTiles(
 @builtin(global_invocation_id) invocation:vec3u,
 @builtin(workgroup_id) tile:vec3u
){
 let row=invocation.x;
 let reservation=vec3u(eventWork[0],eventWork[1],eventWork[2]);
 if(row>=EVENT_ROWS||reservation.z==0u){return;}
 let word=eventWork[4u+row];
 let offset=eventWork[4u+EVENT_ROWS+tile.x]+(word&255u);
 eventPublish(row,word>>8u,offset,reservation);
}
`}
`}function zt(e,t){let n=[],r=[];for(let[i,a]of e.entries()){let e=[...new Set(a.colliders)];if(!e.length||e.some(e=>!Number.isInteger(e)||!t[e]?.isTrigger||a.swept&&t[e].shape.type!==`sphere`))throw Error(`Invalid sensor colliders or swept trigger shapes`);let o=[...new Set(a.targets??t.flatMap((e,t)=>e.isTrigger?[]:[t]))];if(o.some(e=>!Number.isInteger(e)||!t[e]||a.swept&&t[e].shape.type!==`sphere`))throw Error(`Invalid trigger targets`);let s=new Set((a.excludedPairs??[]).map(([t,n])=>{if(!e.includes(t)||!o.includes(n))throw Error(`Invalid excluded trigger pair`);return`${t}:${n}`})),c=a.perCollider?o.map(e=>[e]):[...new Set(o.map(e=>t[e].body))].map(e=>o.filter(n=>t[n].body===e));for(let o of c){let c=t[o[0]].body,l=r.length/2;for(let n of e)for(let e of o)t[e].body===c&&t[n].body!==c&&!s.has(`${n}:${e}`)&&r.push(n,e);let u=r.length/2-l;u&&n.push(i,c,l,u|(a.swept?2147483648:0))}}if(n.length/4>65536||r.length/2>65536)throw Error(`Trigger pair capacity exceeded`);return{groups:new Uint32Array(n.length?n:[0,0,0,0]),pairs:new Uint32Array(r.length?r:[0,0]),count:n.length/4}}function Bt(e,t=0){let n=(e.length-4)/8,r=e[0],i=[];for(let a=Math.max(t,r-n);a<r;a++){let t=4+a%n*8;i.push({sequence:e[t],step:e[t+1],phase:e[t+2]===0?`enter`:`exit`,swept:e[t+3]!==0,trigger:e[t+4],body:e[t+5],triggerCollider:e[t+6],collider:e[t+7]})}return{sequence:r,step:e[1],dropped:Math.max(0,r-t-n),saturated:e[2]!==0,events:i}}function Vt(t,n,r,i,a,o,s,c,l,u=!1,d=!1){let f=[{name:`triggerPrevious`,key:`trigger-previous`,data:i*16},{name:`triggerGroups`,key:`trigger-groups`,data:a.groups},{name:`triggerPairs`,key:`trigger-pairs`,data:a.pairs},{name:`triggerSamples`,key:`trigger-samples`,data:Math.max(1,a.count)*16},{name:`triggerHistory`,key:`trigger-history`,data:Math.max(1,a.count)*16},{name:`triggerEvents`,key:`trigger-events`,data:16+o*32}].map((r,i)=>{let a=l(r.key,r.data);return{name:r.name,buffer:a,location:12+i,resource:t.importBuffer({id:`${n}-${r.key}`,byteLength:a.byteLength,usage:e.STORAGE},a)}}),p=r+jt+`
@group(0) @binding(12) var<storage,read_write> triggerPrevious:array<vec4f>;
@group(0) @binding(13) var<storage,read> triggerGroups:array<vec4u>;
@group(0) @binding(14) var<storage,read> triggerPairs:array<vec2u>;
@group(0) @binding(15) var<storage,read_write> triggerSamples:array<vec4u>;
@group(0) @binding(16) var<storage,read_write> triggerHistory:array<vec4u>;
struct TriggerRecord {stamp:vec4u,identifiers:vec4u}
struct TriggerRing {sequence:u32,step:u32,saturated:u32,reserved:u32,entries:array<TriggerRecord,${o}>}
@group(0) @binding(17) var<storage,read_write> triggerEvents:TriggerRing;
@group(0) @binding(18) var<storage,read> triggerStatistics:array<u32>;
@compute @workgroup_size(64) fn saveTriggers(@builtin(global_invocation_id) invocation:vec3u){let collider=invocation.x;if(collider<COLLIDER_COUNT){triggerPrevious[collider]=vec4f(colliderPosition(collider),0);}}
@compute @workgroup_size(64) fn sampleTriggers(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x;if(index>=${a.count}u){return;}let group=triggerGroups[index];var overlapping=false;var crossed=false;var incomplete=false;var selected=vec2u(0);
 for(var offset=0u;offset<(group.w&0x7fffffffu);offset++){
  let pair=triggerPairs[group.z+offset];if(excludes(pair.x,pair.y)||excludes(pair.y,pair.x)){continue;}
  let radius=bodies.colliders[pair.x].shape.x;
  // Sphere-vs-surface distance is symmetric: avoid GJK/EPA degeneracy when the sphere is the target.
  if(bodies.colliders[pair.x].shape.w==0.0||bodies.colliders[pair.y].shape.w==0.0){
  let sphere=select(pair.y,pair.x,bodies.colliders[pair.x].shape.w==0.0);
  let surfaceCollider=select(pair.x,pair.y,sphere==pair.x);
  let center=colliderLocal(surfaceCollider,colliderPosition(sphere)-colliderPosition(surfaceCollider));
  let targetShape=bodies.colliders[surfaceCollider].shape;if(targetShape.w==6.0&&targetShape.z==0.0&&center.y<0.0){continue;}
  let surface=closestSurface(surfaceCollider,center);
  incomplete=incomplete||surface.complete==0u;
  if(surface.distance<=bodies.colliders[sphere].shape.x){overlapping=true;selected=pair;}
  }${d?`else {
    let firstMesh=bodies.colliders[pair.x].shape.w==3.0;let secondMesh=bodies.colliders[pair.y].shape.w==3.0;
    let firstCount=select(1u,u32(bodies.colliders[pair.x].padding.w),firstMesh);
    let secondCount=select(1u,u32(bodies.colliders[pair.y].padding.w),secondMesh);
    var tested=0u;var found=false;
    for(var firstTriangle=0u;firstTriangle<firstCount&&!found;firstTriangle++){
      for(var secondTriangle=0u;secondTriangle<secondCount;secondTriangle++){
        if(tested>=MESH_TRAVERSAL_BUDGET){incomplete=true;break;}tested++;
        if((firstMesh&&!meshTriangleActive(pair.x,firstTriangle))||(secondMesh&&!meshTriangleActive(pair.y,secondTriangle))){continue;}
        if(!permitsPlaneContact(pair.x,pair.y)||!permitsPlaneContact(pair.y,pair.x)){continue;}
        let hit=convexContact(pair.x,pair.y,select(-1,i32(firstTriangle),firstMesh),select(-1,i32(secondTriangle),secondMesh));
        incomplete=incomplete||hit.status==2u;
        if(hit.status==1u&&hit.depth>=0.0){overlapping=true;selected=pair;found=true;break;}
      }
      if(tested>=MESH_TRAVERSAL_BUDGET){break;}
    }
  }`:``}
  if((group.w&0x80000000u)!=0u){
   let start=triggerPrevious[pair.y].xyz-triggerPrevious[pair.x].xyz;
   let finish=colliderPosition(pair.y)-colliderPosition(pair.x);
   let distance=length(closestSegment(vec3f(0),start,finish));
   if(distance<=radius+bodies.colliders[pair.y].shape.x){crossed=true;if(!overlapping){selected=pair;}}
  }
 }
 triggerSamples[index]=vec4u(select(0u,1u,overlapping)|select(0u,2u,crossed)|select(0u,4u,incomplete),selected,0u);
}
`,m=p+`
const TRIGGER_ENTER:u32=1u;
const TRIGGER_EXIT:u32=2u;
const TRIGGER_SWEPT:u32=4u;
fn eventCommit()->bool{return triggerStatistics[1]==0u&&triggerStatistics[15]==0u;}
fn eventClassify(index:u32)->u32{
 let sample=triggerSamples[index];let previous=triggerHistory[index];
 let overlapping=(sample.x&1u)!=0u;let prior=(previous.x&1u)!=0u;
 if(overlapping&&!prior){return TRIGGER_ENTER;}
 if(!overlapping&&prior){return TRIGGER_EXIT;}
 if(!overlapping&&!prior&&(sample.x&2u)!=0u){return TRIGGER_ENTER|TRIGGER_EXIT|TRIGGER_SWEPT;}
 return 0u;
}
fn eventCount(flags:u32)->u32{return countOneBits(flags&3u);}
fn emitTrigger(sequence:u32,step:u32,group:vec4u,pair:vec2u,phase:u32,swept:u32){
 let slot=(sequence-1u)%${o}u;
 triggerEvents.entries[slot]=TriggerRecord(vec4u(sequence,step,phase,swept),vec4u(group.x,group.y,pair));
}
fn eventPublish(index:u32,flags:u32,offset:u32,reservation:vec3u){
 let sample=triggerSamples[index];
 let swept=select(0u,1u,(flags&TRIGGER_SWEPT)!=0u);
 if((flags&TRIGGER_ENTER)!=0u){
  let sequence=retainedEventSequence(reservation,offset);
  if(sequence!=0u){emitTrigger(sequence,reservation.z,triggerGroups[index],sample.yz,0u,swept);}
 }
 if((flags&TRIGGER_EXIT)!=0u){
  let sequence=retainedEventSequence(reservation,offset+swept);
  if(sequence!=0u){
   let pair=select(triggerHistory[index].yz,sample.yz,swept!=0u);
   emitTrigger(sequence,reservation.z,triggerGroups[index],pair,1u,swept);
  }
 }
 triggerHistory[index]=sample;
}
`,h=(e,r,i)=>{let a=[...s,...f,c].filter(e=>r.includes(e.name)),o=[`bodies`,`triggerGroups`,`triggerPairs`,`triggerStatistics`],l={id:`${n}-${e}`,source:p,entryPoint:e,shaderLayout:{bindings:a.map(e=>{let t={name:e.name,location:e.location,group:0};return e.name===`settings`?{...t,type:`uniform`}:{...t,type:o.includes(e.name)?`read-only-storage`:`storage`}})},bindings:Object.fromEntries(a.map(e=>[e.name,e.buffer]))},u=e=>({encode:({computePass:t})=>{e.kernel.dispatch(t,{bindings:e.bindings,x:Math.max(1,Math.ceil(i/64))})},destroy:()=>e.kernel.destroy()});t.addComputePass({id:l.id,resources:a.map(e=>({buffer:e.resource,usage:e.name===`settings`?`uniform`:o.includes(e.name)?`storage-read`:`storage-read-write`})),compile:()=>u(K(t.device,l)),compileAsync:async()=>u(await q(t.device,l))})};return h(`saveTriggers`,[`positions`,`orientations`,`bodies`,`triggerPrevious`],i),{events:f[5].buffer,history:f[4].buffer,samples:{buffer:f[3].buffer,resource:f[3].resource,count:a.count},sample:()=>h(`sampleTriggers`,[...d?[`settings`]:[],`positions`,`orientations`,`bodies`,`triggerPrevious`,`triggerGroups`,`triggerPairs`,`triggerSamples`,...u?[`targets`]:[]],a.count),publish:()=>{let e=[...f,c].map(({name:e,resource:t,location:n})=>({name:e,resource:t,location:n,readOnly:e===`triggerGroups`||e===`triggerStatistics`}));Lt(t,{id:`${n}-trigger-events`,rowCount:a.count,capacity:o,ring:`triggerEvents`,source:m,classify:e.filter(e=>[`triggerSamples`,`triggerHistory`].includes(e.name)),commit:e.filter(e=>[`triggerEvents`,`triggerStatistics`].includes(e.name)),publish:e.filter(e=>[`triggerGroups`,`triggerSamples`,`triggerHistory`,`triggerEvents`].includes(e.name))})}}}function Ht(t,n,r,i,a,o,s,c,l,u,d){let f=r[0].buffer.byteLength/16,p=f/s,m=r[5],{headOffset:h,linkOffset:g,journalOffset:_,savedKeyOffset:v,savedLinkOffset:y,savedHeadOffset:b,savedHeaderOffset:x,savedManifoldOffset:S,failureOffset:C}=wt(f,p,c,!!d),w=(n,r)=>{let i=l(n,r);return{buffer:i,resource:t.importBuffer({id:i.id,byteLength:r,usage:e.STORAGE|e.COPY_DST},i)}},T=r.slice(0,5).map((e,t)=>w(`checkpoint-${t}`,e.buffer.byteLength)),E=u&&w(`checkpoint-vehicles`,p*u.vehiclesPerInstance*512),D=w(`state-validity`,f*4),O=(e,r,i,o=!1)=>{let s={id:`${n}-${e}`,entryPoint:`main`,source:`${r.map((e,t)=>`@group(0) @binding(${t}) var<storage,${e.writable?`read_write`:`read`}> ${e.name}:array<${e.atomic?`atomic<u32>`:`u32`}>;`).join(`
`)}\n${i}`,shaderLayout:{bindings:r.map((e,t)=>({name:e.name,group:0,location:t,type:e.writable?`storage`:`read-only-storage`}))},bindings:Object.fromEntries(r.map(e=>[e.name,e.buffer]))},c=e=>({encode:({computePass:t})=>{o?e.kernel.dispatchIndirect(t,{bindings:e.bindings,indirectBuffer:a.buffer,indirectOffset:16}):e.kernel.dispatch(t,{bindings:e.bindings,x:1})},destroy:()=>e.kernel.destroy()});t.addComputePass({id:s.id,workload:{commandCount:1},resources:[...r.map(e=>({buffer:e.resource,usage:e.writable?`storage-read-write`:`storage-read`})),...o?[{buffer:a.resource,usage:`indirect`}]:[]],compile:()=>c(K(t.device,s)),compileAsync:async()=>c(await q(t.device,s))})},k=`statistics[1]!=0u||statistics[15]!=0u`,A=d?`${k}||targets[${C+p}u]!=0u`:k,j=e=>`targets[${C}u+${e}]!=0u`,M=d?[{...m,name:`targets`}]:[],N=`let work=invocation.x;if(work>=ensemble[0]*${s}u){return;}
 let body=ensemble[${16+p*8}u+work/${s}u]*${s}u+work%${s}u;`,P=e=>{if(!u||!E)return;let t=u.vehiclesPerInstance;O(e?`rollback-vehicles`:`checkpoint-vehicles`,[{...u.state,name:`vehicle`,writable:e},{...E,name:`snapshot`,writable:!e},{...a,name:`ensemble`},...e?[{...i,name:`statistics`},...M]:[]],`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 ${e?`if(!(${A})){return;}`:``}
 let work=invocation.x;if(work>=ensemble[0]*${t}u){return;}
 let instance=ensemble[${16+p*8}u+work/${t}u];
 ${e&&d?`if(!(${k})&&!(${j(`instance`)})){return;}`:``}
 let row=(instance*${t}u+work%${t}u)*128u;
 for(var word=0u;word<128u;word++){
  ${e?`vehicle[row+word]=snapshot[row+word];`:`snapshot[row+word]=vehicle[row+word];`}
 }
}`,!0)};return{save:()=>{O(`checkpoint-metadata`,[{...m,name:`targets`,writable:!0},{...a,name:`ensemble`},{...D,name:`validity`,writable:!0}],`
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 if(invocation.x==0u){validity[0]=0u;}
 if(invocation.x<8u){targets[${x}u+invocation.x]=targets[${f*8}u+invocation.x];}
 for(var work=invocation.x;work<ensemble[0];work+=64u){
  let instance=ensemble[${16+p*8}u+work];
  targets[${b}u+instance]=targets[${h}u+instance];
  targets[${b+p}u+instance]=targets[${h+p}u+instance];
 }
}`),P(!1),r.slice(0,5).forEach((e,t)=>O(`checkpoint-${t}`,[{...e,name:`state`},{...T[t],name:`snapshot`,writable:!0},{...a,name:`ensemble`}],`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 ${N}
 for(var word=0u;word<4u;word++){snapshot[body*4u+word]=state[body*4u+word];}
}`,!0))},restore:()=>{O(`rollback-contacts`,[{...o,name:`manifolds`,writable:!0},{...m,name:`targets`},{...i,name:`statistics`}],`
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 if(!(${A})){return;}
 let count=targets[${f*8+5}u];
 for(var work=invocation.x;work<count*104u;work+=64u){
  let pair=targets[${_}u+work/104u];let word=work%104u;
  ${d?`if(!(${k})&&!(${j(`pair/${d}u`)})){continue;}`:``}
  manifolds[pair*104u+word]=targets[${S}u+pair*104u+word];
 }
}`),O(`rollback-allocator`,[{...m,name:`targets`,writable:!0},{...a,name:`ensemble`},{...i,name:`statistics`}],`
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 if(!(${A})){return;}
 let count=targets[${f*8+5}u];
 for(var index=invocation.x;index<count;index+=64u){let pair=targets[${_}u+index];
  ${d?`if(!(${k})&&!(${j(`pair/${d}u`)})){continue;}`:``}
  targets[${f*8+8}u+pair*2u]=targets[${v}u+pair*2u];
  targets[${f*8+9}u+pair*2u]=targets[${v+1}u+pair*2u];
  targets[${g}u+pair]=targets[${y}u+pair];
 }
 for(var work=invocation.x;work<ensemble[0];work+=64u){let instance=ensemble[${16+p*8}u+work];
  ${d?`if(!(${k})&&!(${j(`instance`)})){continue;}`:``}
  targets[${h}u+instance]=targets[${b}u+instance];
  targets[${h+p}u+instance]=targets[${b+p}u+instance];
 }
 // Preserve the attempted step's journal list and counters so the next prepare can clear its marks.
 if((${k})&&invocation.x<5u){targets[${f*8}u+invocation.x]=targets[${x}u+invocation.x];}
}`),P(!0),r.slice(0,5).forEach((e,t)=>O(`rollback-${t}`,[{...e,name:`state`,writable:!0},{...T[t],name:`snapshot`},{...i,name:`statistics`},{...a,name:`ensemble`},...M],`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 if(!(${A})){return;}
 ${N}
 ${d?`if(!(${k})&&!(${j(`body/${s}u`)})){return;}`:``}
 for(var word=0u;word<4u;word++){state[body*4u+word]=snapshot[body*4u+word];}
}`,!0))},validate:()=>O(`validate`,[...r.slice(0,4).map((e,t)=>({...e,name:[`positions`,`orientations`,`velocities`,`angularVelocities`][t]})),{...D,name:`validity`,writable:!0,atomic:!0},{...a,name:`ensemble`}],`
fn finite(value:u32)->bool{return abs(bitcast<f32>(value))<=3.402823466e38;}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 ${N}
 var valid=true;
 for(var word=0u;word<4u;word++){let address=body*4u+word;valid=valid&&finite(positions[address])&&finite(orientations[address])&&finite(velocities[address])&&finite(angularVelocities[address]);}
 if(!valid){atomicAdd(&validity[0],1u);}
}`,!0),validity:{...D,count:1}}}function Ut(t,n,r,i,a){let o=r.map((r,i)=>{let o=a(`checkpoint-${i}`,r.buffer.byteLength);return{...r,snapshot:o,snapshotResource:t.importBuffer({id:`${n}-checkpoint-${i}`,byteLength:o.byteLength,usage:e.STORAGE|e.COPY_DST},o)}});t.addCopyPass({id:`${n}-checkpoint`,description:`Save simulation state so an incomplete step can be rolled back.`,resources:o.flatMap(e=>[{buffer:e.resource,usage:`copy-source`},{buffer:e.snapshotResource,usage:`copy-destination`}]),compile:()=>({encode:({commandEncoder:e,getBuffer:t})=>{for(let n of o)e.copyBufferToBuffer({sourceBuffer:t(n.resource),destinationBuffer:t(n.snapshotResource),size:n.buffer.byteLength})}})});let s=()=>{let e=o.map((e,r)=>{let a=Math.ceil(e.buffer.byteLength/256),o=Math.min(a,t.device.limits.maxComputeWorkgroupsPerDimension);return{id:`${n}-restore-${r}`,entryPoint:`restore`,source:`
@group(0) @binding(0) var<storage,read_write> state:array<u32>;
@group(0) @binding(1) var<storage,read> snapshot:array<u32>;
@group(0) @binding(2) var<storage,read> statistics:array<u32>;
@compute @workgroup_size(64) fn restore(@builtin(global_invocation_id) invocation:vec3u){
 if(statistics[1]==0u&&statistics[15]==0u){return;}
 let index=invocation.x+invocation.y*${o*64}u;
 if(index<arrayLength(&state)){state[index]=snapshot[index];}
}`,shaderLayout:{bindings:[{name:`state`,group:0,location:0,type:`storage`},{name:`snapshot`,group:0,location:1,type:`read-only-storage`},{name:`statistics`,group:0,location:2,type:`read-only-storage`}]},bindings:{state:e.buffer,snapshot:e.snapshot,statistics:i.buffer},horizontal:o,vertical:Math.ceil(a/o)}}),r=t=>({encode:({computePass:n})=>{for(let[r,i]of t.entries())i.kernel.dispatch(n,{bindings:i.bindings,x:e[r].horizontal,y:e[r].vertical})},destroy:()=>{for(let e of t)e.kernel.destroy()}});t.addComputePass({id:`${n}-rollback`,description:`Restore saved simulation state when diagnostics reject the step.`,resources:[{buffer:i.resource,usage:`storage-read`},...o.flatMap(e=>[{buffer:e.resource,usage:`storage-read-write`},{buffer:e.snapshotResource,usage:`storage-read`}])],compile:()=>r(e.map(e=>K(t.device,e))),compileAsync:async()=>r(await Promise.all(e.map(e=>q(t.device,e))))})},c=a(`state-validity`,r[0].buffer.byteLength/4),l=t.importBuffer({id:`${n}-state-validity`,byteLength:c.byteLength,usage:e.STORAGE},c);return{save:void 0,restore:s,validate:()=>{let e=[`positions`,`orientations`,`velocities`,`angularVelocities`],i={id:`${n}-validate`,source:`
@group(0) @binding(0) var<storage,read> positions:array<vec4f>;
@group(0) @binding(1) var<storage,read> orientations:array<vec4f>;
@group(0) @binding(2) var<storage,read> velocities:array<vec4f>;
@group(0) @binding(3) var<storage,read> angularVelocities:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> validity:array<u32>;
fn finite(value:vec4f)->bool{return all(abs(value)<=vec4f(3.402823466e38));}
@compute @workgroup_size(64) fn validate(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=arrayLength(&positions)){return;}
 validity[body]=select(1u,0u,finite(positions[body])&&finite(orientations[body])&&finite(velocities[body])&&finite(angularVelocities[body]));
}`,entryPoint:`validate`,shaderLayout:{bindings:[...e.map((e,t)=>({name:e,group:0,location:t,type:`read-only-storage`})),{name:`validity`,group:0,location:4,type:`storage`}]},bindings:{...Object.fromEntries(e.map((e,t)=>[e,r[t].buffer])),validity:c}},a=e=>({encode:({computePass:t})=>{e.kernel.dispatch(t,{bindings:e.bindings,x:Math.ceil(r[0].buffer.byteLength/1024)})},destroy:()=>e.kernel.destroy()});t.addComputePass({id:i.id,description:`Validate body state before publishing the completed simulation step.`,resources:[...r.slice(0,4).map(e=>({buffer:e.resource,usage:`storage-read`})),{buffer:l,usage:`storage-read-write`}],compile:()=>a(K(t.device,i)),compileAsync:async()=>a(await q(t.device,i))})},validity:{buffer:c,resource:l,count:r[0].buffer.byteLength/16}}}function Wt(t,n,r,i,a,o,s){let c=new Float32Array(r.length*12);for(let[e,t]of r.entries())c.set([...t.centerOfMass??[0,0,0],0,...i[e][0],0,...i[e][1],0],e*12);let l=s(`pose-metadata`,c),u=new Float32Array(r.length*16);for(let[e,t]of r.entries())u.set(new m().translate(t.position).multiplyRight(new m().fromQuaternion(X(t.orientation))),e*16);let d=s(`pose-matrices`,u),f=s(`pose-bounds`,r.length*32),p=(r,i)=>({buffer:i,resource:t.importBuffer({id:`${n}-${r}`,byteLength:i.byteLength,usage:e.STORAGE},i)}),h={positions:a,orientations:o,metadata:p(`pose-metadata`,l),matrices:p(`pose-matrices`,d),worldBounds:p(`pose-bounds`,f)},g={id:`${n}-publish-poses`,source:`
struct Bounds {minimum:vec4f,maximum:vec4f}
struct Metadata {center:vec4f,minimum:vec4f,maximum:vec4f}
@group(0) @binding(0) var<storage,read> positions:array<vec4f>;
@group(0) @binding(1) var<storage,read> orientations:array<vec4f>;
@group(0) @binding(2) var<storage,read> metadata:array<Metadata>;
@group(0) @binding(3) var<storage,read_write> matrices:array<mat4x4f>;
@group(0) @binding(4) var<storage,read_write> worldBounds:array<Bounds>;
fn rotate(rotation:vec4f,point:vec3f)->vec3f{return point+2.0*cross(rotation.xyz,cross(rotation.xyz,point)+rotation.w*point);}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) invocation:vec3u){
 let body=invocation.x;if(body>=${r.length}u){return;}
 let rotation=orientations[body];let origin=positions[body].xyz-rotate(rotation,metadata[body].center.xyz);
 let horizontal=rotate(rotation,vec3f(1,0,0));let vertical=rotate(rotation,vec3f(0,1,0));let depth=rotate(rotation,vec3f(0,0,1));
 matrices[body]=mat4x4f(vec4f(horizontal,0),vec4f(vertical,0),vec4f(depth,0),vec4f(origin,1));
 let center=(metadata[body].minimum.xyz+metadata[body].maximum.xyz)*0.5;let extent=(metadata[body].maximum.xyz-metadata[body].minimum.xyz)*0.5;
 let worldCenter=origin+rotate(rotation,center);let worldExtent=abs(horizontal)*extent.x+abs(vertical)*extent.y+abs(depth)*extent.z;
 worldBounds[body]=Bounds(vec4f(worldCenter-worldExtent,0),vec4f(worldCenter+worldExtent,0));
}`,shaderLayout:{bindings:Object.keys(h).map((e,t)=>({name:e,group:0,location:t,type:t<3?`read-only-storage`:`storage`}))},bindings:Object.fromEntries(Object.entries(h).map(([e,t])=>[e,t.buffer]))},_,v=e=>(_=e,{encode:({computePass:t})=>{e.kernel.dispatch(t,{bindings:e.bindings,x:Math.ceil(r.length/64)})},destroy:()=>e.kernel.destroy()});return t.addComputePass({id:g.id,resources:Object.values(h).map((e,t)=>({buffer:e.resource,usage:t<3?`storage-read`:`storage-write`})),compile:()=>v(K(t.device,g)),compileAsync:async()=>v(await q(t.device,g))}),{matrices:d,bounds:f,encode:e=>{let t=e.beginComputePass();_.kernel.dispatch(t,{bindings:_.bindings,x:Math.ceil(r.length/64)}),t.end()}}}var Gt=`
fn heightFieldSample(base:u32,index:u32)->f32{return readGeometry(base+2u+index/4u)[index%4u];}
fn heightFieldCell(width:u32,triangle:u32)->vec2u{
 let cell=triangle/2u;
 return vec2u(cell%(width-1u),cell/(width-1u));
}
fn heightFieldCorners(flags:u32,triangle:u32)->vec3u{
 let second=(triangle&1u)!=0u;
 var corners=select(vec3u(0,1,3),vec3u(0,3,2),second);
 if((flags&1u)!=0u){corners=select(vec3u(0,1,2),vec3u(1,3,2),second);}
 if((flags&2u)!=0u){corners=corners.xzy;}
 return corners;
}
fn heightFieldTriangleIndices(base:u32,triangle:u32)->vec3u{
 let header=readGeometry(base+1u);
 let width=u32(header.z);
 let cell=heightFieldCell(width,triangle);
 let corners=heightFieldCorners(u32(header.w),triangle);
 return vec3u(cell.y*width+cell.x)+(corners/2u)*width+(corners%2u);
}
fn heightFieldTriangleVertex(collider:u32,triangle:u32,corner:u32)->vec3f{
 let base=u32(bodies.colliders[collider].padding.x);
 let steps=readGeometry(base);let header=readGeometry(base+1u);let width=u32(header.z);
 let index=heightFieldTriangleIndices(base,triangle)[corner];
 let position=header.xy+f32(index%width)*steps.xy+f32(index/width)*steps.zw;
 return vec3f(position,heightFieldSample(base,index));
}
fn heightFieldTriangleActive(collider:u32,triangle:u32)->bool{
 let base=u32(bodies.colliders[collider].padding.x);
 let indices=heightFieldTriangleIndices(base,triangle);
 return heightFieldSample(base,indices.x)!=3.402823e38 &&
        heightFieldSample(base,indices.y)!=3.402823e38 &&
        heightFieldSample(base,indices.z)!=3.402823e38;
}
fn heightFieldTriangleData(collider:u32,triangle:u32)->u32{
 let base=u32(bodies.colliders[collider].padding.x);
 let header=readGeometry(base+1u);
 let width=u32(header.z);let flags=u32(header.w);
 let cell=heightFieldCell(width,triangle);let start=cell.y*width+cell.x;
 let first=heightFieldSample(base,start);let second=heightFieldSample(base,start+1u);
 let third=heightFieldSample(base,start+width);let fourth=heightFieldSample(base,start+width+1u);
 if(any(vec4f(first,second,third,fourth)==vec4f(3.402823e38))){return (triangle+1u)*8u;}
 // Remove the quad diagonal only when it joins coplanar triangles.
 if((first-second)+(fourth-third)!=0.0){return (triangle+1u)*8u;}
 let odd=(triangle&1u)!=0u;
 var edge=select(2u,0u,odd);
 if((flags&1u)!=0u){edge=select(1u,2u,odd);}
 if((flags&2u)!=0u){edge=2u-edge;}
 return ((triangle & 0xfffffffeu)+1u)*8u+(1u<<edge);
}
`;function Kt(e){return`
${e?Gt:``}
fn meshTriangleActive(collider:u32,triangle:u32)->bool{
 ${e?`if(bodies.colliders[collider].padding.y<0.0){return heightFieldTriangleActive(collider,triangle);}`:``}
 return true;
}
fn meshTriangleData(collider:u32,triangle:u32)->u32{
 ${e?`if(bodies.colliders[collider].padding.y<0.0){return heightFieldTriangleData(collider,triangle);}`:``}
 return u32(readGeometry(u32(bodies.colliders[collider].padding.z)+triangle).w);
}
fn triangleVertex(collider:u32, triangle:u32, corner:u32)->vec3f {
 ${e?`if(bodies.colliders[collider].padding.y<0.0){return heightFieldTriangleVertex(collider,triangle,corner);}`:``}
 let indices=readGeometry(u32(bodies.colliders[collider].padding.z)+triangle);
 return readGeometry(u32(bodies.colliders[collider].padding.x)+u32(indices[corner])).xyz;
}
// Use the smaller local contact feature, not an elongated world AABB or an
// entire nonconvex mesh. A plane contributes no finite scale of its own.
fn contactFeatureScale(collider:u32,triangle:i32)->f32 {
 if(triangle>=0){
  let first=triangleVertex(collider,u32(triangle),0u);let second=triangleVertex(collider,u32(triangle),1u);let third=triangleVertex(collider,u32(triangle),2u);
  return min(length(second-first),min(length(third-second),length(first-third)));
 }
 let shape=bodies.colliders[collider].shape;
 if(shape.w==0.0){return shape.x;}
 if(shape.w==6.0){return 1e30;}
 if(shape.w==4.0){return max(shape.x,shape.y);}
 if(shape.w==5.0){return min(max(shape.x,shape.y),shape.z*0.5);}
 if(shape.w==1.0){return min(shape.x,min(shape.y,shape.z));}
 let root=u32(bodies.colliders[collider].policies.z);
 let extent=(readGeometry(root+1u).xyz-readGeometry(root).xyz)*0.5;
 return min(extent.x,min(extent.y,extent.z));
}
// Conservative world-space extents prevent a large rotated box's mesh-local
// AABB from expanding into unnecessary whole-mesh traversal.
fn shapeWorldExtent(collider:u32)->vec3f {
 let shape=bodies.colliders[collider].shape;var extent=shape.xyz;
 if(shape.w==0.0){extent=vec3f(shape.x);}
 if(shape.w==4.0){let radius=max(shape.x,shape.y);extent=vec3f(radius,radius+shape.z*0.5,radius);}
 if(shape.w==5.0){let radius=max(shape.x,shape.y);extent=vec3f(radius,shape.z*0.5,radius);}
 if(shape.w==6.0){extent=vec3f(select(1e15,shape.x,shape.x>0.0),0,select(1e15,shape.y,shape.y>0.0));}
 return abs(axis(collider,0u))*extent.x+abs(axis(collider,1u))*extent.y+abs(axis(collider,2u))*extent.z;
}
`}var qt=`
@group(0) @binding(24) var<storage,read_write> minima:array<f32>;
@group(0) @binding(25) var<storage,read_write> maxima:array<f32>;
@compute @workgroup_size(64) fn bounds(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledColliderCount()){return;}let index=scheduledCollider(work);
 let center=colliderPosition(index);let extent=shapeWorldExtent(index)+vec3f(settings.solver.x);
 for(var axisIndex=0u;axisIndex<3u;axisIndex++){
  minima[index*3u+axisIndex]=center[axisIndex]-extent[axisIndex];
  maxima[index*3u+axisIndex]=center[axisIndex]+extent[axisIndex];
 }
}
`;function Jt(e,t=!1){return`
struct ParallelState {
 diagnostics:array<atomic<u32>,4>,
 heads:array<atomic<u32>,BODY_COUNT>,
 degrees:array<atomic<u32>,BODY_COUNT>,
 roots:array<atomic<u32>,BODY_COUNT>,
 flags:array<atomic<u32>,BODY_COUNT>,
 forced:array<atomic<u32>,BODY_COUNT>,
 next:array<u32,PAIR_CAPACITY*2u>,
 deltas:array<vec4f,PAIR_CAPACITY*4u>,
 activePairs:array<u32,PAIR_CAPACITY>,
 solvePairs:array<u32,PAIR_CAPACITY>,
 awakeBodies:array<u32,BODY_COUNT>
}
@group(0) @binding(26) var<storage,read_write> parallelState:ParallelState;
@group(0) @binding(27) var<storage,read_write> parallelDispatch:array<u32,12>;
fn parallelPair(index:u32)->u32 {
 if(COMPACT_CONTACTS){
  if(index>=atomicLoad(&parallelState.diagnostics[1])){return PAIR_CAPACITY;}
  return parallelState.activePairs[index];
 }
 return index;
}
// One bounded scan builds the queue; every iterative solve reuses original manifold IDs.
@compute @workgroup_size(64) fn parallelCompact(@builtin(global_invocation_id) invocation:vec3u){
 ${e?`
 let work=invocation.x;if(work>=atomicLoad(&ensemble[0])){return;}
 let instance=atomicLoad(&ensemble[INSTANCE_QUEUE+work]);var link=atomicLoad(&targets.instanceHeads[instance]);
 loop{if(link==0u){break;}let pair=link-1u;link=targets.links[pair];
  if(manifolds[pair].count==0u){continue;}
  let slot=atomicAdd(&parallelState.diagnostics[1],1u);parallelState.activePairs[slot]=pair;
 }`:`
 let pair=invocation.x;if(pair>=PAIR_CAPACITY||manifolds[pair].count==0u){return;}
 let slot=atomicAdd(&parallelState.diagnostics[1],1u);parallelState.activePairs[slot]=pair;`}

}
@compute @workgroup_size(1) fn parallelDispatchCount(){
 parallelDispatch[0]=(atomicLoad(&parallelState.diagnostics[1])+63u)/64u;
 parallelDispatch[1]=1u;parallelDispatch[2]=1u;parallelDispatch[3]=0u;
}
// Build solver work only after island wake propagation has completed.
@compute @workgroup_size(64) fn parallelActive(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x;
 if(!${e}&&index<BODY_COUNT&&bodyScheduled(index)&&dynamic(index)&&sleepStates[index].y<0.5){
  let slot=atomicAdd(&parallelState.diagnostics[2],1u);parallelState.awakeBodies[slot]=index;
 }
 let pair=parallelPair(index);
 if(pair>=PAIR_CAPACITY||manifolds[pair].count==0u||!colliderScheduled(manifolds[pair].first)){return;}
 let first=colliderBody(getFirstCollider(pair));let second=colliderBody(getSecondCollider(pair));
 if((dynamic(first)&&sleepStates[first].y<0.5)||(dynamic(second)&&sleepStates[second].y<0.5)){
  let slot=atomicAdd(&parallelState.diagnostics[3],1u);parallelState.solvePairs[slot]=pair;
 }
}
@compute @workgroup_size(64) fn parallelActiveBodies(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);
 if(dynamic(body)&&sleepStates[body].y<0.5){let slot=atomicAdd(&parallelState.diagnostics[2],1u);parallelState.awakeBodies[slot]=body;}
}
@compute @workgroup_size(1) fn parallelActiveCount(){
 parallelDispatch[4]=(atomicLoad(&parallelState.diagnostics[3])+63u)/64u;
 parallelDispatch[5]=1u;parallelDispatch[6]=1u;parallelDispatch[7]=0u;
 parallelDispatch[8]=(atomicLoad(&parallelState.diagnostics[2])+63u)/64u;
 parallelDispatch[9]=1u;parallelDispatch[10]=1u;parallelDispatch[11]=0u;
}
fn parallelSolvePair(index:u32)->u32 {
 if(!COMPACT_CONTACTS){
  if(index>=PAIR_CAPACITY||manifolds[index].count==0u){return PAIR_CAPACITY;}
  // Only scheduled contacts were linked. Reuse adjacency to avoid a ninth storage binding.
  let first=colliderBody(getFirstCollider(index));let second=colliderBody(getSecondCollider(index));
  if(atomicLoad(&parallelState.heads[first])==0xffffffffu&&atomicLoad(&parallelState.heads[second])==0xffffffffu){return PAIR_CAPACITY;}
  return index;
 }
 if(index>=atomicLoad(&parallelState.diagnostics[3])){return PAIR_CAPACITY;}
 return parallelState.solvePairs[index];
}
// Parent IDs strictly decrease. A connected chain can require up to BODY_COUNT links
// before compression completes; a fixed 64-link cap rejects valid larger islands.
fn parallelRoot(body:u32)->u32 {
 var current=body;
 for(var iteration=0u;iteration<max(64u,BODY_COUNT);iteration++){
  let parent=atomicLoad(&parallelState.roots[current]);
  if(parent==current){return current;}
  let grandparent=atomicLoad(&parallelState.roots[parent]);
  atomicMin(&parallelState.roots[current],grandparent);current=parent;
 }
 // Incomplete union work prevents sleeping, rather than treating split islands as independent.
 atomicAdd(&parallelState.diagnostics[0],1u);return current;
}
@compute @workgroup_size(1) fn parallelResetCounters(){
 for(var index=0u;index<4u;index++){atomicStore(&parallelState.diagnostics[index],0u);}
}
@compute @workgroup_size(64) fn parallelReset(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;var body=work;if(${e}&&COMPACT_CONTACTS){if(work>=scheduledBodyCount()){return;}body=scheduledBody(work);}
 if(!(${e}&&COMPACT_CONTACTS)&&body<4u){atomicStore(&parallelState.diagnostics[body],0u);}
 if(body>=BODY_COUNT||(${e}&&COMPACT_CONTACTS&&work>=scheduledBodyCount())){return;}
 atomicStore(&parallelState.heads[body],0xffffffffu);atomicStore(&parallelState.degrees[body],0u);
 atomicStore(&parallelState.roots[body],body);atomicStore(&parallelState.flags[body],1u);atomicStore(&parallelState.forced[body],0u);
}
@compute @workgroup_size(64) fn parallelLink(@builtin(global_invocation_id) invocation:vec3u){
 let pair=parallelPair(invocation.x);if(pair>=PAIR_CAPACITY||manifolds[pair].count==0u||!colliderScheduled(manifolds[pair].first)){return;}
 let first=colliderBody(getFirstCollider(pair));let second=colliderBody(getSecondCollider(pair));
 for(var endpoint=0u;endpoint<2u;endpoint++){
  let body=select(first,second,endpoint==1u);let other=select(second,first,endpoint==1u);
  if(!dynamic(body)){continue;}
  let edge=pair*2u+endpoint;
  parallelState.next[edge]=atomicExchange(&parallelState.heads[body],edge);
  atomicAdd(&parallelState.degrees[body],1u);
  if(bodies.bodies[other].motion.x==2.0&&length(velocities[other].xyz)+length(angularVelocities[other].xyz)>0.000001){atomicStore(&parallelState.forced[body],1u);}
 }
}
@compute @workgroup_size(64) fn parallelUnion(@builtin(global_invocation_id) invocation:vec3u){
 let pair=parallelPair(invocation.x);if(pair>=PAIR_CAPACITY||manifolds[pair].count==0u||!colliderScheduled(manifolds[pair].first)){return;}
 let first=colliderBody(getFirstCollider(pair));let second=colliderBody(getSecondCollider(pair));
 if(!dynamic(first)||!dynamic(second)){return;}
 for(var iteration=0u;iteration<max(64u,BODY_COUNT);iteration++){
  let firstRoot=parallelRoot(first);let secondRoot=parallelRoot(second);
  if(firstRoot==secondRoot){return;}
  let larger=max(firstRoot,secondRoot);let smaller=min(firstRoot,secondRoot);
  if(atomicMin(&parallelState.roots[larger],smaller)==larger){return;}
 }
 atomicAdd(&parallelState.diagnostics[0],1u);
}
@compute @workgroup_size(64) fn parallelCompress(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);if(!bodyScheduled(body)){return;}
 sleepStates[body].z=f32(parallelRoot(body));
}
@compute @workgroup_size(64) fn parallelWakeRoots(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);if(!bodyScheduled(body)||!dynamic(body)){return;}
 if(sleepStates[body].y<0.5||atomicLoad(&parallelState.forced[body])>0u){atomicStore(&parallelState.flags[u32(sleepStates[body].z)],0u);}
}
@compute @workgroup_size(64) fn parallelWakeBodies(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);if(!bodyScheduled(body)||!dynamic(body)){return;}
 if(atomicLoad(&parallelState.flags[u32(sleepStates[body].z)])==0u||atomicLoad(&parallelState.diagnostics[0])>0u){
  if(sleepStates[body].y>0.5||atomicLoad(&parallelState.forced[body])>0u){sleepStates[body].x=0.0;}
  sleepStates[body].y=0.0;
 }
}
fn writePairDeltas(pair:u32,first:u32,second:u32,impulse:vec3f,firstTorque:vec3f,secondTorque:vec3f){
 parallelState.deltas[pair*4u]=vec4f(select(vec3f(0),-impulse*velocities[first].w,dynamic(first)),0);
 parallelState.deltas[pair*4u+1u]=vec4f(select(vec3f(0),inverseInertia(first,firstTorque),dynamic(first)),0);
 parallelState.deltas[pair*4u+2u]=vec4f(select(vec3f(0),impulse*velocities[second].w,dynamic(second)),0);
 parallelState.deltas[pair*4u+3u]=vec4f(select(vec3f(0),inverseInertia(second,secondTorque),dynamic(second)),0);
}
@compute @workgroup_size(64) fn parallelWarm(@builtin(global_invocation_id) invocation:vec3u){
 let pair=parallelSolvePair(invocation.x);if(pair>=PAIR_CAPACITY){return;}
 for(var index=0u;index<4u;index++){parallelState.deltas[pair*4u+index]=vec4f(0);}
 if(manifolds[pair].count==0u){return;}
 let first=colliderBody(getFirstCollider(pair));let second=colliderBody(getSecondCollider(pair));
 if((sleepStates[first].y>0.5||!dynamic(first))&&(sleepStates[second].y>0.5||!dynamic(second))){return;}
 var impulse=vec3f(0);var firstTorque=vec3f(0);var secondTorque=vec3f(0);
 for(var slot=0u;slot<manifolds[pair].count;slot++){
  let contact=manifolds[pair].contacts[slot];let increment=contact.normal.xyz*contact.impulse.x+contact.tangent.xyz;
  impulse+=increment;firstTorque-=cross(contact.point.xyz-positions[first].xyz,increment);secondTorque+=cross(contact.point.xyz-positions[second].xyz,increment);
 }
 writePairDeltas(pair,first,second,impulse,firstTorque,secondTorque);
}
@compute @workgroup_size(64) fn parallelPairs(@builtin(global_invocation_id) invocation:vec3u){
 let pair=parallelSolvePair(invocation.x);if(pair>=PAIR_CAPACITY){return;}
 for(var index=0u;index<4u;index++){parallelState.deltas[pair*4u+index]=vec4f(0);}
 if(manifolds[pair].count==0u){return;}
 let firstCollider=getFirstCollider(pair);let secondCollider=getSecondCollider(pair);
 let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);
 if((sleepStates[first].y>0.5||!dynamic(first))&&(sleepStates[second].y>0.5||!dynamic(second))){return;}
 let relaxation=settings.stability.w/f32(max(1u,max(atomicLoad(&parallelState.degrees[first]),atomicLoad(&parallelState.degrees[second]))));
 var firstLinear=velocities[first].xyz;var secondLinear=velocities[second].xyz;
 var firstAngular=angularVelocities[first].xyz;var secondAngular=angularVelocities[second].xyz;
 ${t?`
 // Solve the contact patch locally, then relax the whole block once. No extra dispatches.
 var contacts:array<Contact,4>;
 for(var slot=0u;slot<manifolds[pair].count;slot++){contacts[slot]=manifolds[pair].contacts[slot];}
 for(var sweep=0u;sweep<2u;sweep++){
 `:``}
 for(var slot=0u;slot<manifolds[pair].count;slot++){
  var contact=${t?`contacts[slot]`:`manifolds[pair].contacts[slot]`};let point=contact.point.xyz;let normal=contact.normal.xyz;
  let firstLever=point-positions[first].xyz;let secondLever=point-positions[second].xyz;
  let relative=secondLinear+cross(secondAngular,secondLever)-firstLinear-cross(firstAngular,firstLever);
  let normalMass=effectiveMass(first,second,point,normal);if(normalMass<=0.0){continue;}
  let bias=min(settings.stability.z,settings.stability.y*max(0.0,contact.point.w-settings.solver.x)/settings.gravity.w);
  let desiredImpulse=max(0.0,contact.impulse.x+(max(bias,contact.normal.w)-dot(relative,normal))/normalMass);
  let change=(desiredImpulse-contact.impulse.x)*${t?`1.0`:`relaxation`};contact.impulse.x+=change;
  var impulse=normal*change;
  if(dynamic(first)){firstLinear-=impulse*velocities[first].w;firstAngular-=inverseInertia(first,cross(firstLever,impulse));}
  if(dynamic(second)){secondLinear+=impulse*velocities[second].w;secondAngular+=inverseInertia(second,cross(secondLever,impulse));}
  let after=secondLinear+cross(secondAngular,secondLever)-firstLinear-cross(firstAngular,firstLever);
  let tangent=solveFriction(firstCollider,secondCollider,contact,after);
  var relaxedTangent=contact.tangent.xyz+(tangent-contact.tangent.xyz)*${t?`1.0`:`relaxation`};
  // A falling normal impulse must shrink the cone even when under-relaxing.
  let staticLimit=frictionCoefficient(firstCollider,secondCollider,false)*contact.impulse.x;
  if(length(relaxedTangent)>staticLimit){relaxedTangent*=staticLimit/max(1e-30,length(relaxedTangent));}
  impulse=relaxedTangent-contact.tangent.xyz;contact.tangent=vec4f(relaxedTangent,0);
  if(dynamic(first)){firstLinear-=impulse*velocities[first].w;firstAngular-=inverseInertia(first,cross(firstLever,impulse));}
  if(dynamic(second)){secondLinear+=impulse*velocities[second].w;secondAngular+=inverseInertia(second,cross(secondLever,impulse));}
  ${t?`contacts[slot]`:`manifolds[pair].contacts[slot]`}=contact;
 }
 ${t?`
 }
 // Interpolation of feasible impulses preserves the friction cone, including unloading.
 for(var slot=0u;slot<manifolds[pair].count;slot++){
  let previous=manifolds[pair].contacts[slot];
  manifolds[pair].contacts[slot].impulse.x=mix(previous.impulse.x,contacts[slot].impulse.x,relaxation);
  manifolds[pair].contacts[slot].tangent=mix(previous.tangent,contacts[slot].tangent,relaxation);
 }
 `:``}
 parallelState.deltas[pair*4u]=vec4f((firstLinear-velocities[first].xyz)*${t?`relaxation`:`1.0`},0);
 parallelState.deltas[pair*4u+1u]=vec4f((firstAngular-angularVelocities[first].xyz)*${t?`relaxation`:`1.0`},0);
 parallelState.deltas[pair*4u+2u]=vec4f((secondLinear-velocities[second].xyz)*${t?`relaxation`:`1.0`},0);
 parallelState.deltas[pair*4u+3u]=vec4f((secondAngular-angularVelocities[second].xyz)*${t?`relaxation`:`1.0`},0);
}
@compute @workgroup_size(64) fn parallelGather(@builtin(global_invocation_id) invocation:vec3u){
 var body=invocation.x;
 if(COMPACT_CONTACTS){if(body>=atomicLoad(&parallelState.diagnostics[2])){return;}body=parallelState.awakeBodies[body];}if(body>=BODY_COUNT||!dynamic(body)||sleepStates[body].y>0.5){return;}
 var linear=vec3f(0);var angular=vec3f(0);var edge=atomicLoad(&parallelState.heads[body]);if(edge==0xffffffffu){return;}
 loop{if(edge==0xffffffffu){break;}let pair=edge/2u;let endpoint=edge%2u;
  linear+=parallelState.deltas[pair*4u+endpoint*2u].xyz;angular+=parallelState.deltas[pair*4u+endpoint*2u+1u].xyz;edge=parallelState.next[edge];
 }
 velocities[body]=vec4f(velocities[body].xyz+linear,velocities[body].w);angularVelocities[body]=vec4f(angularVelocities[body].xyz+angular,0);
}
@compute @workgroup_size(64) fn parallelAdvance(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);finishBody(body);${e?``:`atomicStore(&parallelState.flags[body],1u);`}
}
@compute @workgroup_size(64) fn parallelPrepareSleep(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work<scheduledBodyCount()){let body=scheduledBody(work);atomicStore(&parallelState.flags[body],1u);}
}
@compute @workgroup_size(64) fn parallelMarkSleep(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);if(!bodyScheduled(body)||!dynamic(body)){return;}
 if(settings.sleep.x<=0.0||sleepStates[body].x<settings.sleep.x||atomicLoad(&parallelState.diagnostics[0])>0u){atomicStore(&parallelState.flags[u32(sleepStates[body].z)],0u);}
}
@compute @workgroup_size(64) fn parallelSleep(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);if(!bodyScheduled(body)||!dynamic(body)){return;}
 if(atomicLoad(&parallelState.flags[u32(sleepStates[body].z)])>0u){sleepStates[body].y=1.0;velocities[body]=vec4f(0,0,0,velocities[body].w);angularVelocities[body]=vec4f(0);}
}
`}var Yt=`
const MESH_TASK_CAPACITY:u32=65536u;
struct MeshTask { key:vec4u, point:vec4f, normal:vec4f }
struct MeshTasks { count:atomic<u32>, overflow:atomic<u32>, unresolved:atomic<u32>, incomplete:atomic<u32>, entries:array<MeshTask,65536> }
@group(0) @binding(10) var<storage,read_write> meshTasks:MeshTasks;
${Mt}
struct Simplex { points: array<SupportVertex,4>, count: u32 }
struct ConvexHit { point: vec3f, normal: vec3f, depth: f32, status: u32 }
struct EPAFace { indices: vec3u, normal: vec3f, distance: f32 }
fn shapeSupport(collider:u32,direction:vec3f,triangle:i32)->vec3f {return colliderPosition(collider)+rotate(colliderRotation(collider),localShapeSupport(collider,colliderLocal(collider,direction),triangle));}
// Clip an unbounded plane to this pair's conservative footprint. The patch
// contains every possible contact without putting huge coordinates into GJK.
fn pairShapeSupport(collider:u32,other:u32,direction:vec3f,triangle:i32)->vec3f {
 let shape=bodies.colliders[collider].shape;
 if(shape.w!=6.0){return shapeSupport(collider,direction,triangle);}
 let center=colliderLocal(collider,colliderPosition(other)-colliderPosition(collider));
 let extent=shapeWorldExtent(other);let localDirection=colliderLocal(collider,direction);
 var point=vec3f(0);
 for(var coordinate=0u;coordinate<2u;coordinate++){
  let component=coordinate*2u;let halfExtent=shape[coordinate];
  let radius=dot(abs(axis(collider,component)),extent)+settings.solver.x*2.0;
  var lower=center[component]-radius;var upper=center[component]+radius;
  if(halfExtent>0.0){lower=-halfExtent;upper=halfExtent;}
  point[component]=select(lower,upper,localDirection[component]>=0.0);
 }
 return colliderPosition(collider)+rotate(colliderRotation(collider),point);
}
fn permitsPlaneContact(plane:u32,other:u32)->bool {
 let shape=bodies.colliders[plane].shape;
 return shape.w!=6.0||shape.z!=0.0||dot(colliderPosition(other)-colliderPosition(plane),axis(plane,1u))>=0.0;
}
fn minkowski(first:u32,second:u32,direction:vec3f,firstTriangle:i32,secondTriangle:i32,scale:f32)->SupportVertex {
 let maximumComponent=max(abs(direction.x),max(abs(direction.y),abs(direction.z)));
 let searchDirection=direction/max(maximumComponent,1e-30);
 var vertex:SupportVertex;vertex.first=pairShapeSupport(first,second,searchDirection,firstTriangle);vertex.second=pairShapeSupport(second,first,-searchDirection,secondTriangle);
 vertex.difference=(vertex.first-vertex.second+searchDirection/max(length(searchDirection),1e-20)*settings.solver.x)/scale;return vertex;
}
fn perpendicular(direction:vec3f)->vec3f {return cross(direction,select(vec3f(1,0,0),vec3f(0,1,0),abs(direction.x)>abs(direction.y)));}
fn reduceLine(simplex:ptr<function,Simplex>)->vec3f {
 let start=(*simplex).points[0].difference;let edge=(*simplex).points[1].difference-start;
 if(dot(edge,-start)>0.0){var direction=cross(cross(edge,-start),edge);if(dot(direction,direction)<1e-18){direction=perpendicular(edge);}return direction;}
 (*simplex).count=1u;return -start;
}
fn reduceTriangle(simplex:ptr<function,Simplex>)->vec3f {
 let start=(*simplex).points[0].difference;let first=(*simplex).points[1].difference-start;let second=(*simplex).points[2].difference-start;let normal=cross(first,second);
 if(dot(cross(normal,second),-start)>0.0){
  if(dot(second,-start)>0.0){(*simplex).points[1]=(*simplex).points[2];(*simplex).count=2u;return reduceLine(simplex);}
  (*simplex).count=2u;return reduceLine(simplex);
 }
 if(dot(cross(first,normal),-start)>0.0){(*simplex).count=2u;return reduceLine(simplex);}
 if(dot(normal,-start)>=0.0){return normal;}
 let temporary=(*simplex).points[1];(*simplex).points[1]=(*simplex).points[2];(*simplex).points[2]=temporary;return -normal;
}
fn reduceTetrahedron(simplex:ptr<function,Simplex>)->vec4f {
 let start=(*simplex).points[0].difference;
 for(var face=0u;face<3u;face++){
  let first=1u+face%3u;let second=1u+(face+1u)%3u;let opposite=1u+(face+2u)%3u;
  var normal=cross((*simplex).points[first].difference-start,(*simplex).points[second].difference-start);
  if(dot(normal,(*simplex).points[opposite].difference-start)>0.0){normal=-normal;}
  if(dot(normal,-start)>1e-10){let firstVertex=(*simplex).points[first];let secondVertex=(*simplex).points[second];(*simplex).points[1]=firstVertex;(*simplex).points[2]=secondVertex;(*simplex).count=3u;return vec4f(reduceTriangle(simplex),0);}
 }
 return vec4f(0,0,0,1);
}
fn makeEPAFace(vertices:ptr<function,array<SupportVertex,64>>,first:u32,second:u32,third:u32,interior:vec3f)->EPAFace {
 var result:EPAFace;result.indices=vec3u(first,second,third);
 let point=(*vertices)[first].difference;var normal=cross((*vertices)[second].difference-point,(*vertices)[third].difference-point);
 if(dot(normal,interior-point)>0.0){normal=-normal;result.indices=vec3u(first,third,second);}
 result.normal=normal/max(length(normal),1e-20);result.distance=dot(result.normal,point);return result;
}
fn faceHit(vertices:ptr<function,array<SupportVertex,64>>,face:EPAFace,scale:f32)->ConvexHit {
 let first=(*vertices)[face.indices.x];let second=(*vertices)[face.indices.y];let third=(*vertices)[face.indices.z];
 let weights=triangleWeights(face.normal*face.distance,first.difference,second.difference,third.difference);
 var hit:ConvexHit;hit.point=((first.first+first.second)*weights.x+(second.first+second.second)*weights.y+(third.first+third.second)*weights.z)*0.5;
 hit.normal=face.normal;hit.depth=face.distance*scale-settings.solver.x;hit.status=1u;return hit;
}
fn convexContact(first:u32,second:u32,firstTriangle:i32,secondTriangle:i32)->ConvexHit {
 // Analytic sphere/triangle witnesses avoid EPA noise at coplanar tessellation seams.
 let sphereFirst=bodies.colliders[first].shape.w==0.0&&secondTriangle>=0;
 let sphereSecond=bodies.colliders[second].shape.w==0.0&&firstTriangle>=0;
 if(sphereFirst||sphereSecond){
  let sphere=select(second,first,sphereFirst);let mesh=select(first,second,sphereFirst);
  let triangle=u32(select(firstTriangle,secondTriangle,sphereFirst));
  let center=colliderLocal(mesh,colliderPosition(sphere)-colliderPosition(mesh));
  let firstPoint=triangleVertex(mesh,triangle,0u);let secondPoint=triangleVertex(mesh,triangle,1u);let thirdPoint=triangleVertex(mesh,triangle,2u);
  let extent=max(abs(secondPoint-firstPoint),abs(thirdPoint-firstPoint));
  let normalization=max(max(extent.x,max(extent.y,extent.z)),1e-20);
  let firstEdge=(secondPoint-firstPoint)/normalization;let secondEdge=(thirdPoint-firstPoint)/normalization;
  let weights=triangleWeights((center-firstPoint)/normalization,vec3f(0),firstEdge,secondEdge);
  let closest=firstPoint+(secondPoint-firstPoint)*weights.y+(thirdPoint-firstPoint)*weights.z;
  let faceNormal=normalize(cross(firstEdge,secondEdge));
  let delta=center-closest;let magnitude=length(delta);let radius=bodies.colliders[sphere].shape.x;
  var hit:ConvexHit;if(magnitude>radius+settings.solver.x){return hit;}
  let internalEdges=meshTriangleData(mesh,triangle)%8u;
  // Opposite barycentric coordinate identifies an edge. Internal coplanar edges are
  // not collision ridges: their adjacent triangle owns the face witness instead.
  for(var edge=0u;edge<3u;edge++){
   if((internalEdges&(1u<<edge))!=0u&&weights[(edge+2u)%3u]<=1e-7&&weights[edge]>1e-7&&weights[(edge+1u)%3u]>1e-7){
    let tangential=delta-faceNormal*dot(delta,faceNormal);
    if(length(tangential)>max(1e-8,radius*1e-6)){return hit;}
   }
  }
  var normal=faceNormal;
  if(magnitude>1e-12){normal=delta/magnitude;}
  let worldNormal=rotate(colliderRotation(mesh),normal);
  let worldClosest=colliderPosition(mesh)+rotate(colliderRotation(mesh),closest);
  hit.point=(worldClosest+colliderPosition(sphere)-worldNormal*radius)*0.5;
  hit.normal=select(worldNormal,-worldNormal,sphereFirst);hit.depth=radius-magnitude;hit.status=1u;return hit;
 }

 // Normalize by local feature size and independently cap EPA's world-space tolerance.
 let scale=max(min(contactFeatureScale(first,firstTriangle),contactFeatureScale(second,secondTriangle)),1e-12);
 let distanceTolerance=min(0.0001,0.0001/scale);
 var miss:ConvexHit;var simplex:Simplex;simplex.count=1u;var direction=colliderPosition(second)-colliderPosition(first);if(length(direction)<1e-8){direction=vec3f(1,0,0);}
 simplex.points[0]=minkowski(first,second,direction,firstTriangle,secondTriangle,scale);direction=-simplex.points[0].difference;
 var intersected=false;
 for(var iteration=0u;iteration<48u;iteration++){
  if(length(direction)<1e-12){direction=vec3f(0,1,0);}
  let vertex=minkowski(first,second,direction,firstTriangle,secondTriangle,scale);if(dot(vertex.difference,direction)<0.0){return miss;}
  for(var index=simplex.count;index>0u;index--){simplex.points[index]=simplex.points[index-1u];}simplex.points[0]=vertex;simplex.count++;
  if(simplex.count==2u){direction=reduceLine(&simplex);}else if(simplex.count==3u){direction=reduceTriangle(&simplex);}else{let reduced=reduceTetrahedron(&simplex);if(reduced.w>0.5){intersected=true;break;}direction=reduced.xyz;}
 }
 if(!intersected){miss.status=2u;return miss;}
 var vertices:array<SupportVertex,64>;for(var index=0u;index<4u;index++){vertices[index]=simplex.points[index];}
 let interior=(vertices[0].difference+vertices[1].difference+vertices[2].difference+vertices[3].difference)*0.25;
 var faces:array<EPAFace,128>;faces[0]=makeEPAFace(&vertices,0u,1u,2u,interior);faces[1]=makeEPAFace(&vertices,0u,3u,1u,interior);faces[2]=makeEPAFace(&vertices,0u,2u,3u,interior);faces[3]=makeEPAFace(&vertices,1u,3u,2u,interior);
 var faceCount=4u;var vertexCount=4u;
 for(var iteration=0u;iteration<48u;iteration++){
  var nearest=0u;var distance=1e30;
  for(var index=0u;index<faceCount;index++){if(dot(faces[index].normal,faces[index].normal)>0.5&&faces[index].distance<distance){distance=faces[index].distance;nearest=index;}}
  if(distance==1e30){miss.status=2u;return miss;}
  let face=faces[nearest];let vertex=minkowski(first,second,face.normal,firstTriangle,secondTriangle,scale);
  if(dot(vertex.difference,face.normal)-distance<distanceTolerance){return faceHit(&vertices,face,scale);}
  if(vertexCount>=64u){miss.status=2u;return miss;}
  var edges:array<vec2u,256>;var edgeCount=0u;var retained=0u;
  for(var index=0u;index<faceCount;index++){
   let candidate=faces[index];
   if(dot(candidate.normal,vertex.difference-vertices[candidate.indices.x].difference)>1e-7){
    for(var side=0u;side<3u;side++){
     let edge=vec2u(candidate.indices[side],candidate.indices[(side+1u)%3u]);var cancelled=false;
     for(var previous=0u;previous<edgeCount;previous++){if(all(edges[previous]==edge.yx)){edges[previous]=vec2u(0xffffffffu);cancelled=true;break;}}
     if(!cancelled){if(edgeCount>=256u){miss.status=2u;return miss;}edges[edgeCount]=edge;edgeCount++;}
    }
   }else{faces[retained]=candidate;retained++;}
  }
  vertices[vertexCount]=vertex;faceCount=retained;
  for(var index=0u;index<edgeCount;index++){if(edges[index].x!=0xffffffffu){if(faceCount>=128u){miss.status=2u;return miss;}faces[faceCount]=makeEPAFace(&vertices,edges[index].x,edges[index].y,vertexCount,interior);faceCount++;}}
  vertexCount++;
 }
 miss.status=2u;return miss;
}
fn appendConvexContact(pair:u32,hit:ConvexHit,previous:Manifold,first:u32,second:u32,firstTriangle:i32,secondTriangle:i32){
 if(hit.status==2u){manifolds[pair].padding.x++;atomicAdd(&meshTasks.unresolved,1u);return;}
 if(hit.status!=1u||hit.depth < -settings.solver.x){return;}
 var slot=manifolds[pair].count;
 for(var index=0u;index<slot;index++){if(distance(manifolds[pair].contacts[index].point.xyz,hit.point)<settings.solver.w&&dot(manifolds[pair].contacts[index].normal.xyz,hit.normal)>0.95){if(hit.depth>manifolds[pair].contacts[index].point.w){storeFeatureContact(pair,index,hit.point,hit.normal,hit.depth,previous,first,second,firstTriangle,secondTriangle);}return;}}
 if(slot>=4u){slot=0u;for(var index=1u;index<4u;index++){if(manifolds[pair].contacts[index].point.w<manifolds[pair].contacts[slot].point.w){slot=index;}}if(hit.depth<=manifolds[pair].contacts[slot].point.w){return;}}
 storeFeatureContact(pair,slot,hit.point,hit.normal,hit.depth,previous,first,second,firstTriangle,secondTriangle);manifolds[pair].count=min(4u,manifolds[pair].count+1u);
}

fn addMeshCounter(counter:ptr<storage,atomic<u32>,read_write>,increment:u32)->u32 {
 var previous=atomicLoad(counter);
 loop {
  let replacement=previous+min(increment,0xffffffffu-previous);
  let exchanged=atomicCompareExchangeWeak(counter,previous,replacement);
  if(exchanged.exchanged){return previous;}
  previous=exchanged.old_value;
 }
}
fn reserveMeshTasks(requested:u32)->vec2u {
 let reserved=addMeshCounter(&meshTasks.count,requested);
 let start=min(reserved,MESH_TASK_CAPACITY);
 let retained=min(requested,MESH_TASK_CAPACITY-start);
 atomicMax(&targets.dispatch,(start+retained+31u)/32u);
 if(retained<requested){addMeshCounter(&meshTasks.overflow,requested-retained);}
 return vec2u(start,retained);
}
fn queueMeshPairContacts(pair:u32,first:u32,second:u32,previous:Manifold){
 // Traverse the smaller mesh outside; every candidate still retains both original IDs.
 let outerMesh=select(first,second,bodies.colliders[first].padding.w>bodies.colliders[second].padding.w);
 let queryMesh=select(first,second,outerMesh==first);
 let outerOffset=u32(bodies.colliders[outerMesh].policies.z);
 let outerCount=u32(bodies.colliders[outerMesh].policies.w);
 let queryOffset=u32(bodies.colliders[queryMesh].policies.z);
 let queryCount=u32(bodies.colliders[queryMesh].policies.w);
 let queryCenter=colliderLocal(outerMesh,colliderPosition(queryMesh)-colliderPosition(outerMesh));
 let queryExtent=shapeWorldExtent(queryMesh);
 var outerExtent=vec3f(0);
 for(var coordinate=0u;coordinate<3u;coordinate++){
  outerExtent[coordinate]=dot(abs(axis(outerMesh,coordinate)),queryExtent)+settings.solver.x;
 }
 let outerLower=queryCenter-outerExtent;let outerUpper=queryCenter+outerExtent;
 var candidates=0u;var written=0u;var reservation=vec2u(0);
 for(var traversal=0u;traversal<2u;traversal++){
  var work=0u;var exhausted=false;var outerNode=0u;
  loop {
   if(outerNode>=outerCount){break;}
   if(work>=MESH_TRAVERSAL_BUDGET){exhausted=true;break;}work++;
   let minimum=readGeometry(outerOffset+outerNode*3u);
   let maximum=readGeometry(outerOffset+outerNode*3u+1u);
   if(any(minimum.xyz>maximum.xyz)||any(maximum.xyz<outerLower)||any(minimum.xyz>outerUpper)){outerNode=u32(minimum.w);continue;}
   if(maximum.w>0.0){
    let start=u32(readGeometry(outerOffset+outerNode*3u+2u).x);
    for(var offset=0u;offset<u32(maximum.w);offset++){
     if(work>=MESH_TRAVERSAL_BUDGET){exhausted=true;break;}work++;
     let outerTriangle=start+offset;
     if(!meshTriangleActive(outerMesh,outerTriangle)){continue;}
     var lower=vec3f(3.402823e38);var upper=vec3f(-3.402823e38);
     for(var corner=0u;corner<3u;corner++){
      let worldPoint=colliderPosition(outerMesh)+rotate(colliderRotation(outerMesh),triangleVertex(outerMesh,outerTriangle,corner));
      let point=colliderLocal(queryMesh,worldPoint-colliderPosition(queryMesh));
      lower=min(lower,point);upper=max(upper,point);
     }
     lower-=vec3f(settings.solver.x);upper+=vec3f(settings.solver.x);
     var queryNode=0u;
     loop {
      if(queryNode>=queryCount){break;}
      if(work>=MESH_TRAVERSAL_BUDGET){exhausted=true;break;}work++;
      let queryMinimum=readGeometry(queryOffset+queryNode*3u);
      let queryMaximum=readGeometry(queryOffset+queryNode*3u+1u);
      if(any(queryMinimum.xyz>queryMaximum.xyz)||any(queryMaximum.xyz<lower)||any(queryMinimum.xyz>upper)){queryNode=u32(queryMinimum.w);continue;}
      if(queryMaximum.w>0.0){
       let queryStart=u32(readGeometry(queryOffset+queryNode*3u+2u).x);
       for(var queryIndex=0u;queryIndex<u32(queryMaximum.w);queryIndex++){
        if(work>=MESH_TRAVERSAL_BUDGET){exhausted=true;break;}work++;
        let queryTriangle=queryStart+queryIndex;
        if(!meshTriangleActive(queryMesh,queryTriangle)){continue;}
        let firstPoint=triangleVertex(queryMesh,queryTriangle,0u);
        let secondPoint=triangleVertex(queryMesh,queryTriangle,1u);
        let thirdPoint=triangleVertex(queryMesh,queryTriangle,2u);
        if(any(max(firstPoint,max(secondPoint,thirdPoint))<lower)||any(min(firstPoint,min(secondPoint,thirdPoint))>upper)){continue;}
        if(traversal==0u){candidates++;}
        else if(written<reservation.y){
         meshTasks.entries[reservation.x+written].key=vec4u(first,second,
          select(queryTriangle,outerTriangle,outerMesh==first),select(outerTriangle,queryTriangle,outerMesh==first));
         written++;
        }
       }
      }
      if(exhausted){break;}queryNode++;
     }
     if(exhausted){break;}
    }
   }
   if(exhausted){break;}outerNode++;
  }
  if(traversal==0u){
   if(exhausted){addMeshCounter(&meshTasks.incomplete,1u);}
   reservation=reserveMeshTasks(candidates);
  }
 }
 manifolds[pair].padding=vec3u(previous.count,reservation.x,reservation.y);
}

fn collideExtended(pair:u32,first:u32,second:u32,previous:Manifold){
 if(any(abs(colliderPosition(second)-colliderPosition(first))>shapeWorldExtent(first)+shapeWorldExtent(second)+vec3f(settings.solver.x))){return;}
 let firstShape=bodies.colliders[first].shape;let secondShape=bodies.colliders[second].shape;
 var firstRadius=length(firstShape.xyz);var secondRadius=length(secondShape.xyz);
 if(firstShape.w==0.0){firstRadius=firstShape.x;}if(secondShape.w==0.0){secondRadius=secondShape.x;}
 if(firstShape.w==4.0||firstShape.w==5.0){firstRadius=max(firstShape.x,firstShape.y)+firstShape.z*0.5;}if(secondShape.w==4.0||secondShape.w==5.0){secondRadius=max(secondShape.x,secondShape.y)+secondShape.z*0.5;}
 if(firstShape.w!=6.0&&secondShape.w!=6.0&&distance(colliderPosition(first),colliderPosition(second))>firstRadius+secondRadius+settings.solver.x){return;}
 if(!permitsPlaneContact(first,second)||!permitsPlaneContact(second,first)){return;}
 // Two unbounded zero-volume surfaces do not define a finite contact manifold.
 if(firstShape.w==6.0&&secondShape.w==6.0){manifolds[pair].padding.x++;atomicAdd(&meshTasks.unresolved,1u);return;}
 let firstMesh=bodies.colliders[first].shape.w==3.0;let secondMesh=bodies.colliders[second].shape.w==3.0;
 if(!firstMesh&&!secondMesh){appendConvexContact(pair,convexContact(first,second,-1,-1),previous,first,second,-1,-1);return;}
 if(firstMesh&&secondMesh){queueMeshPairContacts(pair,first,second,previous);return;}
 let mesh=select(second,first,firstMesh);let convex=select(first,second,firstMesh);
 var lower=vec3f(0);var upper=vec3f(0);
 for(var index=0u;index<3u;index++){let direction=axis(mesh,index);lower[index]=colliderLocal(mesh,pairShapeSupport(convex,mesh,-direction,-1)-colliderPosition(mesh))[index]-settings.solver.x;upper[index]=colliderLocal(mesh,pairShapeSupport(convex,mesh,direction,-1)-colliderPosition(mesh))[index]+settings.solver.x;}
 let offset=u32(bodies.colliders[mesh].policies.z);let count=u32(bodies.colliders[mesh].policies.w);
 var candidates=0u;var written=0u;var taskStart=0u;var taskCount=0u;
 for(var traversal=0u;traversal<2u;traversal++){
 var node=0u;var work=0u;var exhausted=false;
 loop{if(node>=count){break;}if(work>=MESH_TRAVERSAL_BUDGET){exhausted=true;break;}work++;let minimum=readGeometry(offset+node*3u);let maximum=readGeometry(offset+node*3u+1u);
  if(any(minimum.xyz>maximum.xyz)||any(maximum.xyz<lower)||any(minimum.xyz>upper)){node=u32(minimum.w);continue;}
  if(maximum.w>0.0){let start=u32(readGeometry(offset+node*3u+2u).x);for(var index=0u;index<u32(maximum.w);index++){
   if(work>=MESH_TRAVERSAL_BUDGET){exhausted=true;break;}work++;
   if(!meshTriangleActive(mesh,start+index)){continue;}
   let firstPoint=triangleVertex(mesh,start+index,0u);let secondPoint=triangleVertex(mesh,start+index,1u);let thirdPoint=triangleVertex(mesh,start+index,2u);
   if(any(max(firstPoint,max(secondPoint,thirdPoint))<lower)||any(min(firstPoint,min(secondPoint,thirdPoint))>upper)){continue;}
   if(traversal==0u){candidates++;}
   else if(written<taskCount){meshTasks.entries[taskStart+written].key=vec4u(first,second,select(0xffffffffu,start+index,firstMesh),select(start+index,0xffffffffu,firstMesh));written++;}
  }}
  if(exhausted){break;}node++;
 }
 if(traversal==0u){if(exhausted){addMeshCounter(&meshTasks.incomplete,1u);}let reservation=reserveMeshTasks(candidates);taskStart=reservation.x;taskCount=reservation.y;}
 }
 manifolds[pair].padding=vec3u(previous.count,taskStart,taskCount);
}
@compute @workgroup_size(32) fn meshCollide(@builtin(global_invocation_id) invocation:vec3u){
 let index=invocation.x;if(index>=min(atomicLoad(&meshTasks.count),MESH_TASK_CAPACITY)){return;}
 let key=meshTasks.entries[index].key;
 let hit=convexContact(key.x,key.y,i32(key.z),i32(key.w));
 meshTasks.entries[index].point=vec4f(hit.point,hit.depth);meshTasks.entries[index].normal=vec4f(hit.normal,f32(hit.status));
}
fn collectMeshContacts(){
 for(var pair=0u;pair<PAIR_CAPACITY;pair++){
  let first=getFirstCollider(pair);let second=getSecondCollider(pair);
  if(first>=second||(bodies.colliders[first].shape.w!=3.0&&bodies.colliders[second].shape.w!=3.0)){continue;}
  var previous=manifolds[pair];previous.count=previous.padding.x;
  let start=manifolds[pair].padding.y;let count=manifolds[pair].padding.z;
  manifolds[pair].count=0u;manifolds[pair].padding.x=0u;
  for(var index=0u;index<count;index++){let task=meshTasks.entries[start+index];var hit:ConvexHit;hit.point=task.point.xyz;hit.depth=task.point.w;hit.normal=task.normal.xyz;hit.status=u32(task.normal.w);appendConvexContact(pair,hit,previous,first,second,i32(task.key.z),i32(task.key.w));}
 }
}
`;function Xt(e,t=!1,n){let r=n?`${n}u`:`PAIR_CAPACITY`,i=`
const EMPTY_PAIR:u32=0u;
const DELETED_PAIR:u32=0xffffffffu;
fn metadataWord(component:u32)->u32{return bodies.geometry[component/4u][component%4u];}
fn candidateCount()->u32{return min(metadataWord(${e.diagnosticOffset}u),PAIR_CAPACITY);}
fn candidatePair(index:u32)->vec2u{let component=${e.pairOffset}u+index*2u;return vec2u(metadataWord(component),metadataWord(component+1u));}
fn getFirstCollider(pair:u32)->u32{return manifolds[pair].first;}
fn getSecondCollider(pair:u32)->u32{return manifolds[pair].second;}
fn claimManifold(first:u32,second:u32)->u32{
 let key=((first<<16u)|second)+1u;
 var mixed=(key^(key>>16u))*2246822519u;
 mixed=(mixed^(mixed>>13u))*3266489917u;
 ${n?`let instanceIndex=first/INSTANCE_COLLIDERS;let base=instanceIndex*${r};`:`let base=0u;`}
 let origin=(mixed^(mixed>>16u))&(${r}-1u);
 for(var attempt=0u;attempt<8u;attempt++){
  var reusable=DELETED_PAIR;var observed=DELETED_PAIR;
  for(var probe=0u;probe<min(${r},128u);probe++){
   let slot=base+((origin+probe)&(${r}-1u));let stored=atomicLoad(&targets.keys[slot].key);
   if(stored==key){targets.keys[slot].epoch=targets.frame;manifolds[slot].first=first;manifolds[slot].second=second;return slot;}
   if(stored==DELETED_PAIR&&reusable==DELETED_PAIR){reusable=slot;observed=DELETED_PAIR;}
   if(stored==EMPTY_PAIR){if(reusable==DELETED_PAIR){reusable=slot;observed=EMPTY_PAIR;}break;}
  }
  if(reusable==DELETED_PAIR){break;}
  let claimed=atomicCompareExchangeWeak(&targets.keys[reusable].key,observed,key);
  if(claimed.exchanged){
   targets.keys[reusable].epoch=targets.frame;manifolds[reusable].previousCount=0u;
   manifolds[reusable].first=first;manifolds[reusable].second=second;return reusable;
  }
 }
 ${n?`atomicStore(&targets.instanceFailures[instanceIndex],1u);atomicStore(&targets.instanceFailures[INSTANCE_COUNT],1u);`:`atomicAdd(&targets.cacheDropped,1u);`}
 return DELETED_PAIR;
}
var<workgroup> cacheEpoch:u32;
@compute @workgroup_size(64) fn prepare(@builtin(local_invocation_index) invocation:u32){
 if(invocation==0u){targets.frame++;cacheEpoch=targets.frame;atomicStore(&targets.cacheDropped,0u);}
 workgroupBarrier();
 for(var pair=invocation;pair<PAIR_CAPACITY;pair+=64u){
  let existing=atomicLoad(&targets.keys[pair].key);
  if(existing!=EMPTY_PAIR&&existing!=DELETED_PAIR&&!colliderScheduled(manifolds[pair].first)){targets.keys[pair].epoch=cacheEpoch;continue;}
  manifolds[pair].previousCount=manifolds[pair].count;
  manifolds[pair].count=0u;manifolds[pair].padding=vec3u(0);
  let key=atomicLoad(&targets.keys[pair].key);
  if(key!=EMPTY_PAIR&&key!=DELETED_PAIR&&cacheEpoch-targets.keys[pair].epoch>2u){
   atomicStore(&targets.keys[pair].key,DELETED_PAIR);manifolds[pair].previousCount=0u;
  }
 }
}
`;return t&&(i=i.replaceAll(`targets.keys[slot].epoch=targets.frame;`,`targets.keys[slot].epoch=targets.instanceFrames[first/INSTANCE_COLLIDERS];`),i=i.replace(`targets.keys[reusable].epoch=targets.frame;`,`
   journalManifold(reusable,observed);atomicAdd(&targets.reserved2,1u);
   let instance=first/INSTANCE_COLLIDERS;
   targets.links[reusable]=atomicExchange(&targets.instanceHeads[instance],reusable+1u);
   targets.keys[reusable].epoch=targets.instanceFrames[instance];`),i=i.slice(0,i.indexOf(`var<workgroup> cacheEpoch`))+`
// Every slot has one owner during preparation and one successful claimant during discovery.
// A retired slot reused in this step retains its first snapshot and appears once in the journal.
fn journalManifold(pair:u32,key:u32){
 if(targets.journalMarks[pair]!=0u){return;}
 targets.journalKeys[pair]=vec2u(key,targets.keys[pair].epoch);targets.journalLinks[pair]=targets.links[pair];
 targets.journalManifolds[pair]=manifolds[pair];targets.journalMarks[pair]=1u;
 let index=atomicAdd(&targets.reserved0,1u);targets.journalSlots[index]=pair;
}
@compute @workgroup_size(64) fn prepareStart(@builtin(local_invocation_index) invocation:u32){
 let count=atomicLoad(&targets.reserved0);
 for(var index=invocation;index<count;index+=64u){targets.journalMarks[targets.journalSlots[index]]=0u;}
 storageBarrier();
 if(invocation==0u){targets.frame++;atomicStore(&targets.reserved0,0u);atomicStore(&targets.reserved1,0u);atomicStore(&targets.reserved2,0u);atomicStore(&targets.cacheDropped,0u);${n?`atomicStore(&targets.instanceFailures[INSTANCE_COUNT],0u);`:``}}
}
@compute @workgroup_size(64) fn prepare(@builtin(global_invocation_id) invocation:vec3u){
 let work=invocation.x;if(work>=atomicLoad(&ensemble[0])){return;}
 let instance=atomicLoad(&ensemble[INSTANCE_QUEUE+work]);
 ${n?`atomicStore(&targets.instanceFailures[instance],0u);`:``}
 targets.instanceFrames[instance]++;let epoch=targets.instanceFrames[instance];
 var previous=0u;var link=atomicLoad(&targets.instanceHeads[instance]);
 loop{
  if(link==0u){break;}let pair=link-1u;let next=targets.links[pair];journalManifold(pair,atomicLoad(&targets.keys[pair].key));atomicAdd(&targets.reserved1,1u);
  manifolds[pair].previousCount=manifolds[pair].count;manifolds[pair].count=0u;manifolds[pair].padding=vec3u(0);
  if(epoch-targets.keys[pair].epoch>2u){
   atomicStore(&targets.keys[pair].key,DELETED_PAIR);manifolds[pair].previousCount=0u;
   if(previous==0u){atomicStore(&targets.instanceHeads[instance],next);}else{targets.links[previous-1u]=next;}
  }else{previous=link;}
  link=next;
 }
}
`),i}function Zt(e,t,n=e,r=!1,i,a=!1,o=65536,s=`fn jointActive(body:u32)->bool{return false;} fn jointExcluded(first:u32,second:u32)->bool{return false;}`,c=!1,l=0,u=0,d=0,f=!0,p,m,h=!1,g=!1,_){return`
const COMPACT_CONTACTS:bool=${f};
const BODY_COUNT: u32 = ${e}u;
const COLLIDER_COUNT: u32 = ${n}u;
const ITERATIONS: u32 = ${t}u;
const MESH_TRAVERSAL_BUDGET:u32=${o}u;
const PAIR_CAPACITY:u32=${i?.maximumPairs??n*n}u;
struct Body { inertia: vec4f, inertiaOrientation: vec4f, motion: vec4f }
struct Collider { shape: vec4f, position: vec4f, orientation: vec4f, material: vec4f, policies: vec4f, padding: vec4f }
struct Metadata { bodies: array<Body, BODY_COUNT>, colliders: array<Collider, COLLIDER_COUNT>, exclusions: array<vec2f, COLLIDER_COUNT>, geometry: array<vec4u> }
struct Target { position: vec4f, orientation: vec4f }
struct CacheKey { key:atomic<u32>, epoch:u32 }
struct GeneralConstraint {axes:vec4f,limits:vec4f,control:vec4f,drive:vec4f}
struct JointState {impulses:array<f32,8>, control:vec4f, limits:vec4f, motor:vec4f, drive:vec4f, spring:vec4f, general:GeneralConstraint}
struct Targets { entries:array<Target,BODY_COUNT>, dispatch:atomic<u32>, vertical:u32, depth:u32 ${i?`, frame:u32, cacheDropped:atomic<u32>, reserved0:${m?`atomic<u32>`:`u32`}, reserved1:${m?`atomic<u32>`:`u32`}, reserved2:${m?`atomic<u32>`:`u32`}, keys:array<CacheKey,PAIR_CAPACITY>`:``}${m?`, instanceHeads:array<atomic<u32>,${e/m}>, instanceFrames:array<u32,${e/m}>, links:array<u32,PAIR_CAPACITY>, journalMarks:array<u32,PAIR_CAPACITY>, journalSlots:array<u32,PAIR_CAPACITY>, journalKeys:array<vec2u,PAIR_CAPACITY>, journalLinks:array<u32,PAIR_CAPACITY>, savedHeads:array<u32,${e/m}>, savedFrames:array<u32,${e/m}>, savedHeader:array<u32,8>, journalManifolds:array<Manifold,PAIR_CAPACITY>${_?`, instanceFailures:array<atomic<u32>,${e/m+1}>`:``}`:``}${d?`, joints:array<JointState,${d}>`:``} }
struct Contact { point: vec4f, normal: vec4f, impulse: vec4f, tangent: vec4f, firstAnchor:vec4f, secondAnchor:vec4f }
struct Manifold { contacts: array<Contact, 4>, count: u32, first:u32, second:u32, previousCount:u32, padding: vec3u, terrainRevision:u32 }
struct Settings { gravity: vec4f, solver: vec4f, sleep: vec4f, stability: vec4f }
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> orientations: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> angularVelocities: array<vec4f>;
@group(0) @binding(5) var<storage, read> bodies: Metadata;
@group(0) @binding(6) var<storage, read_write> manifolds: array<Manifold>;
@group(0) @binding(7) var<storage, read_write> sleepStates: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> targets: Targets;
${et(e,m,p,r)}
${i?Xt(i,!!m,_):`
fn getFirstCollider(pair:u32)->u32{return pair/COLLIDER_COUNT;}
fn getSecondCollider(pair:u32)->u32{return pair%COLLIDER_COUNT;}
`}
fn rotate(rotation: vec4f, vector: vec3f) -> vec3f {
  return vector + 2.0 * cross(rotation.xyz, cross(rotation.xyz, vector) + rotation.w * vector);
}
fn local(body: u32, vector: vec3f) -> vec3f {return rotate(vec4f(-orientations[body].xyz, orientations[body].w), vector);}
fn multiplyRotation(first: vec4f, second: vec4f) -> vec4f {return vec4f(first.w*second.xyz+second.w*first.xyz+cross(first.xyz,second.xyz),first.w*second.w-dot(first.xyz,second.xyz));}
fn colliderBody(collider: u32) -> u32 {return u32(bodies.colliders[collider].position.w);}
fn colliderPosition(collider: u32) -> vec3f {let body=colliderBody(collider);return positions[body].xyz+rotate(orientations[body],bodies.colliders[collider].position.xyz);}
fn colliderRotation(collider: u32) -> vec4f {return multiplyRotation(orientations[colliderBody(collider)],bodies.colliders[collider].orientation);}
fn colliderLocal(collider: u32, vector: vec3f) -> vec3f {let rotation=colliderRotation(collider);return rotate(vec4f(-rotation.xyz,rotation.w),vector);}
fn axis(collider: u32, index: u32) -> vec3f {var unit=vec3f(0);unit[index]=1;return rotate(colliderRotation(collider),unit);}
fn readGeometry(index:u32)->vec4f{return bitcast<vec4f>(bodies.geometry[index]);}
fn excludes(first:u32,second:u32)->bool {
 ${p?`if(first/${p}u!=second/${p}u){return true;}`:``}
 if(jointExcluded(colliderBody(first),colliderBody(second))){return true;}
 let range=bodies.exclusions[first];let start=u32(range.x);let count=u32(range.y);
 var lower=0u;var upper=count;
 loop{if(lower>=upper){break;}let middle=(lower+upper)/2u;let component=start+middle;
  if(u32(readGeometry(component/4u)[component%4u])<second){lower=middle+1u;}else{upper=middle;}}
 let component=start+lower;
 return lower<count && u32(readGeometry(component/4u)[component%4u])==second;
}
fn bodyCenter(body:u32)->vec3f {let metadata=bodies.bodies[body];return vec3f(metadata.inertia.w,metadata.motion.zw);}
fn dynamic(body: u32) -> bool {return bodies.bodies[body].motion.x==1.0;}
fn principalRotation(body: u32) -> vec4f {return multiplyRotation(orientations[body],bodies.bodies[body].inertiaOrientation);}
fn combineMaterial(first: f32, second: f32, firstPolicy: f32, secondPolicy: f32, friction: bool) -> f32 {
 let policy=min(firstPolicy,secondPolicy);
 if(policy==0.0) {return (first+second)*0.5;} if(policy==1.0) {return min(first,second);}
 if(policy==2.0) {return max(first,second);} if(policy==3.0) {return first*second;}
 return select(min(first,second),sqrt(first*second),friction);
}
fn frictionCoefficient(first: u32, second: u32, sliding: bool) -> f32 {
 let firstMaterial=bodies.colliders[first].material;let secondMaterial=bodies.colliders[second].material;
 return combineMaterial(select(firstMaterial.y,firstMaterial.z,sliding),select(secondMaterial.y,secondMaterial.z,sliding),bodies.colliders[first].policies.y,bodies.colliders[second].policies.y,true);
}
fn inverseInertia(body: u32, vector: vec3f) -> vec3f {
 let rotation=principalRotation(body);return rotate(rotation,rotate(vec4f(-rotation.xyz,rotation.w),vector)*bodies.bodies[body].inertia.xyz);
}
fn extent(body: u32, direction: vec3f) -> f32 {
 if(bodies.colliders[body].shape.w == 0.0) {return bodies.colliders[body].shape.x;}
 return dot(abs(colliderLocal(body,direction)), bodies.colliders[body].shape.xyz);
}
fn support(body: u32, direction: vec3f) -> vec3f {
 if(bodies.colliders[body].shape.w == 0.0) {return colliderPosition(body) + direction * bodies.colliders[body].shape.x;}
 let side=select(vec3f(-1),vec3f(1),colliderLocal(body,direction)>=vec3f(0));
 return colliderPosition(body) + rotate(colliderRotation(body), side*bodies.colliders[body].shape.xyz);
}
fn vertex(body: u32, index: u32) -> vec3f {
 let side=vec3f(select(-1.0,1.0,(index&1u)!=0u),select(-1.0,1.0,(index&2u)!=0u),select(-1.0,1.0,(index&4u)!=0u));
 return colliderPosition(body)+rotate(colliderRotation(body),side*bodies.colliders[body].shape.xyz);
}
fn pointVelocity(body: u32, point: vec3f) -> vec3f {
 return velocities[body].xyz+cross(angularVelocities[body].xyz,point-positions[body].xyz);
}
fn applyImpulse(body: u32, point: vec3f, impulse: vec3f) {
 if(!dynamic(body)) {return;}
 velocities[body]=vec4f(velocities[body].xyz+impulse*velocities[body].w,velocities[body].w);
 angularVelocities[body]=vec4f(angularVelocities[body].xyz+inverseInertia(body,cross(point-positions[body].xyz,impulse)),0);
}
fn impulseResponse(first:u32,second:u32,point:vec3f,direction:vec3f)->vec3f {
 let firstLever=point-positions[first].xyz;let secondLever=point-positions[second].xyz;
 return direction*(velocities[first].w+velocities[second].w)+
 cross(inverseInertia(first,cross(firstLever,direction)),firstLever)+cross(inverseInertia(second,cross(secondLever,direction)),secondLever);
}
fn effectiveMass(first:u32,second:u32,point:vec3f,direction:vec3f)->f32 {
 return dot(direction,impulseResponse(first,second,point,direction));
}
// Solve the coupled two-dimensional tangent response, then project the accumulated
// impulse into the static cone or onto the dynamic cone. No arbitrary slip-speed switch.
fn solveFriction(firstCollider:u32,secondCollider:u32,contact:Contact,relative:vec3f)->vec3f {
 let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);
 let normal=contact.normal.xyz;let point=contact.point.xyz;
 let reference=select(vec3f(1,0,0),vec3f(0,1,0),abs(normal.x)>0.7);
 let firstTangent=normalize(cross(normal,reference));let secondTangent=cross(normal,firstTangent);
 let firstResponse=impulseResponse(first,second,point,firstTangent);
 let secondResponse=impulseResponse(first,second,point,secondTangent);
 let firstDiagonal=dot(firstTangent,firstResponse);let secondDiagonal=dot(secondTangent,secondResponse);
 let coupling=dot(firstTangent,secondResponse);let determinant=firstDiagonal*secondDiagonal-coupling*coupling;
 var increment=vec2f(0);
 let slip=vec2f(dot(relative,firstTangent),dot(relative,secondTangent));
 if(determinant>1e-6*firstDiagonal*secondDiagonal&&firstDiagonal>0.0&&secondDiagonal>0.0){
  increment=vec2f(secondDiagonal*slip.x-coupling*slip.y,firstDiagonal*slip.y-coupling*slip.x)/determinant;
 }else{
  // Locked inertia can make both coordinates describe one rotational DOF.
  // For a rank-one positive semidefinite K, K+ = K / trace(K)^2.
  let trace=firstDiagonal+secondDiagonal;
  if(trace>0.0){increment=vec2f((firstDiagonal/trace)*slip.x+(coupling/trace)*slip.y,(coupling/trace)*slip.x+(secondDiagonal/trace)*slip.y)/max(1e-30,trace);}
 }
 var tangent=contact.tangent.xyz-normal*dot(contact.tangent.xyz,normal)-firstTangent*increment.x-secondTangent*increment.y;
 let magnitude=length(tangent);let staticLimit=frictionCoefficient(firstCollider,secondCollider,false)*contact.impulse.x;
 if(magnitude>staticLimit){
  let dynamicLimit=frictionCoefficient(firstCollider,secondCollider,true)*contact.impulse.x;
  tangent*=min(1.0,dynamicLimit/max(1e-30,magnitude));
 }
 return tangent;
}
@compute @workgroup_size(64) fn integrate(@builtin(global_invocation_id) invocation: vec3u) {
 ${r&&!m?`if(invocation.x==0u){atomicStore(&meshTasks.count,0u);atomicStore(&meshTasks.overflow,0u);atomicStore(&meshTasks.unresolved,0u);atomicStore(&meshTasks.incomplete,0u);atomicStore(&targets.dispatch,0u);targets.vertical=1u;targets.depth=1u;}`:``}
 let work=invocation.x;if(work>=scheduledBodyCount()){return;}let body=scheduledBody(work);
 let rotation=orientations[body]; orientations[body]=select(vec4f(0,0,0,1),normalize(rotation),dot(rotation,rotation)>0.000001);
 if(bodies.bodies[body].motion.x==2.0 && targets.entries[body].position.w>0.0) {
  velocities[body]=vec4f((targets.entries[body].position.xyz-positions[body].xyz)/settings.gravity.w,0);
  var difference=multiplyRotation(targets.entries[body].orientation,vec4f(-rotation.xyz,rotation.w));
  if(difference.w<0.0) {difference=-difference;}
  let sine=length(difference.xyz); var angular=vec3f(0);
  if(sine>0.000001) {angular=difference.xyz*(2.0*atan2(sine,difference.w)/(sine*settings.gravity.w));}
  angularVelocities[body]=vec4f(angular,0);return;
 }
 if(!dynamic(body) || sleepStates[body].y>0.5) {return;}
 velocities[body]=vec4f(velocities[body].xyz+settings.gravity.xyz*settings.gravity.w*bodies.bodies[body].motion.y,velocities[body].w);
 velocities[body]=vec4f(velocities[body].xyz*exp(-f32(${l})*settings.gravity.w),velocities[body].w);
 angularVelocities[body]=vec4f(angularVelocities[body].xyz*exp(-f32(${u})*settings.gravity.w),angularVelocities[body].w);
}
// Keys describe analytic features or a deterministic cooked surface triangle.
// Anchor distance remains mandatory: equal face keys alone cannot transfer friction.
fn contactFeature(collider:u32,point:vec3f,normal:vec3f)->u32 {
 let shape=bodies.colliders[collider].shape;
 if(shape.w==0.0){return 1u;}
 if(shape.w==1.0){
  var key=0u;
  // The midpoint moves inside the box as depth changes. Identify its supporting
  // face/edge/vertex from the outward local normal, independently of penetration.
  let tolerance=max(abs(normal.x),max(abs(normal.y),abs(normal.z)))*1e-4;
  for(var component=0u;component<3u;component++){
   var side=0u;
   if(abs(normal[component])>tolerance){side=select(1u,2u,normal[component]>=0.0);}
   key+=side*(1u<<(component*2u));
  }
  return key+1u;
 }
 if(shape.w==6.0){return select(1u,2u,normal.y<0.0);}
 if(shape.w==4.0||shape.w==5.0){return select(select(2u,3u,point.y>shape.z*0.5-1e-6),1u,point.y< -shape.z*0.5+1e-6);}
 if(shape.w==3.0){return 0u;}
 var nearest=1e30;var feature=0u;
 // Bounded by cooked triangle count. Mesh callers can supply the exact triangle key.
 for(var triangle=0u;triangle<u32(bodies.colliders[collider].padding.w);triangle++){
  let first=triangleVertex(collider,triangle,0u);let second=triangleVertex(collider,triangle,1u);let third=triangleVertex(collider,triangle,2u);
  let crossProduct=cross(second-first,third-first);let magnitude=length(crossProduct);
  let separation=abs(dot(point-first,crossProduct))/max(magnitude,1e-20);
  let alignment=abs(dot(normal,crossProduct))/max(magnitude,1e-20);
  let score=separation+(1.0-alignment)*settings.solver.w;
  if(score<nearest){nearest=score;feature=triangle;}
 }
 return meshTriangleData(collider,feature)/8u;
}
fn cookedContactFeature(collider:u32,triangle:i32,fallback:u32)->u32 {
 if(triangle<0){return fallback;}
 return meshTriangleData(collider,u32(triangle))/8u;
}
fn storeFeatureContact(pair: u32, slot: u32, point: vec3f, normal: vec3f, depth: f32, previous: Manifold, firstCollider: u32, secondCollider: u32, firstTriangle:i32, secondTriangle:i32) {
 let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);
 var contact: Contact; contact.point=vec4f(point,depth); contact.normal=vec4f(normal,0);
 let closing=dot(pointVelocity(second,point)-pointVelocity(first,point),normal);
 contact.normal.w=select(0.0,-closing*combineMaterial(bodies.colliders[firstCollider].material.x,bodies.colliders[secondCollider].material.x,bodies.colliders[firstCollider].policies.x,bodies.colliders[secondCollider].policies.x,false),closing < -settings.solver.z);
 // Match in material coordinates: common translation must not invalidate a contact.
 let firstAnchor=colliderLocal(firstCollider,point-colliderPosition(firstCollider));
 let secondAnchor=colliderLocal(secondCollider,point-colliderPosition(secondCollider));
 let firstFeature=cookedContactFeature(firstCollider,firstTriangle,contactFeature(firstCollider,firstAnchor,colliderLocal(firstCollider,normal)));
 let secondFeature=cookedContactFeature(secondCollider,secondTriangle,contactFeature(secondCollider,secondAnchor,colliderLocal(secondCollider,-normal)));
 contact.firstAnchor=vec4f(firstAnchor,f32(firstFeature));
 contact.secondAnchor=vec4f(secondAnchor,f32(secondFeature));
 var nearest=2.0*settings.solver.w*settings.solver.w; var found=false;
 for(var old=0u;old<previous.count;old++) {
  var used=false;
  for(var retained=0u;retained<max(slot,manifolds[pair].count);retained++) {if(retained!=slot&&manifolds[pair].contacts[retained].impulse.y==f32(old+1u)) {used=true;}}
  if(used) {continue;}
  let cached=previous.contacts[old];
  if(u32(cached.firstAnchor.w)!=firstFeature||u32(cached.secondAnchor.w)!=secondFeature){continue;}
  let firstDelta=cached.firstAnchor.xyz-firstAnchor;let secondDelta=cached.secondAnchor.xyz-secondAnchor;
  let firstDistance=dot(firstDelta,firstDelta);let secondDistance=dot(secondDelta,secondDelta);
  if(max(firstDistance,secondDistance)>settings.solver.w*settings.solver.w){continue;}
  let distance=firstDistance+secondDistance;
  if(distance<nearest && dot(cached.normal.xyz,normal)>0.95) {
   nearest=distance; contact.impulse=cached.impulse; contact.tangent=cached.tangent; contact.impulse.y=f32(old+1u); found=true;
  }
 }
 if(found) {
  contact.normal.w=0.0;
  contact.impulse.x*=settings.stability.x;contact.tangent=vec4f(contact.tangent.xyz*settings.stability.x,0);
  var tangent=contact.tangent.xyz-normal*dot(contact.tangent.xyz,normal);
  let limit=frictionCoefficient(firstCollider,secondCollider,false)*contact.impulse.x;
  if(length(tangent)>limit) {tangent*=limit/max(0.000001,length(tangent));}
  contact.tangent=vec4f(tangent,0);
 }
 manifolds[pair].contacts[slot]=contact;
}
struct BoxContactPatch { points:array<vec3f,16>, count:u32 }
fn clipBoxContact(reference:u32,incident:u32,faceAxis:u32,referenceNormal:vec3f,tolerance:f32)->BoxContactPatch {
 let referenceCenter=colliderPosition(reference)+referenceNormal*bodies.colliders[reference].shape[faceAxis];
 var incidentAxis=0u;var maximumAlignment=0.0;
 for(var index=0u;index<3u;index++) {let alignment=abs(dot(axis(incident,index),referenceNormal));if(alignment>maximumAlignment) {maximumAlignment=alignment;incidentAxis=index;}}
 let incidentNormal=axis(incident,incidentAxis)*select(1.0,-1.0,dot(axis(incident,incidentAxis),referenceNormal)>0.0);
 let incidentCenter=colliderPosition(incident)+incidentNormal*bodies.colliders[incident].shape[incidentAxis];
 let firstTangent=axis(incident,(incidentAxis+1u)%3u)*bodies.colliders[incident].shape[(incidentAxis+1u)%3u];
 let secondTangent=axis(incident,(incidentAxis+2u)%3u)*bodies.colliders[incident].shape[(incidentAxis+2u)%3u];
 var polygon: array<vec3f, 16>;var temporary: array<vec3f, 16>;
 polygon[0]=incidentCenter-firstTangent-secondTangent;polygon[1]=incidentCenter+firstTangent-secondTangent;
 polygon[2]=incidentCenter+firstTangent+secondTangent;polygon[3]=incidentCenter-firstTangent+secondTangent;
 var vertexCount=4u;
 for(var boundary=0u;boundary<4u;boundary++) {
  let tangentAxis=(faceAxis+1u+boundary/2u)%3u;
  let direction=axis(reference,tangentAxis)*select(-1.0,1.0,boundary%2u==0u);
  let limit=bodies.colliders[reference].shape[tangentAxis];var outputCount=0u;
  for(var index=0u;index<vertexCount;index++) {
   let start=polygon[index];let end=polygon[(index+1u)%vertexCount];
   let startDistance=dot(start-referenceCenter,direction)-limit;let endDistance=dot(end-referenceCenter,direction)-limit;
   if(startDistance<=0.0) {temporary[outputCount]=start;outputCount++;}
   if((startDistance<=0.0)!=(endDistance<=0.0)) {temporary[outputCount]=mix(start,end,startDistance/(startDistance-endDistance));outputCount++;}
  }
  vertexCount=outputCount;for(var index=0u;index<vertexCount;index++) {polygon[index]=temporary[index];}
 }
 var contactPatch:BoxContactPatch;
 for(var index=0u;index<vertexCount;index++) {if(dot(referenceCenter-polygon[index],referenceNormal)>=-tolerance) {contactPatch.points[contactPatch.count]=polygon[index];contactPatch.count++;}}
 return contactPatch;
}
fn storeContact(pair:u32,slot:u32,point:vec3f,normal:vec3f,depth:f32,previous:Manifold,first:u32,second:u32){
 storeFeatureContact(pair,slot,point,normal,depth,previous,first,second,-1,-1);
}
${Kt(g)}
${i?qt:``}
${r?m?Yt.replace(`for(var pair=0u;pair<PAIR_CAPACITY;pair++){`,`for(var index=0u;index<atomicLoad(&targets.reserved0);index++){let pair=targets.journalSlots[index];if(manifolds[pair].padding.z==0u){continue;}`):Yt:``}
// SAT separates oriented boxes along all six face normals and nine edge cross products.
@compute @workgroup_size(64) fn collide(@builtin(global_invocation_id) invocation: vec3u) {
 ${i?`
 let candidate=invocation.x;if(candidate>=candidateCount()){return;}
 let colliders=candidatePair(candidate);let first=colliders.x;let second=colliders.y;
 if(bodies.colliders[first].material.w!=0.0||bodies.colliders[second].material.w!=0.0||first>=second||colliderBody(first)==colliderBody(second)||excludes(first,second)||excludes(second,first)||(!dynamic(colliderBody(first))&&!dynamic(colliderBody(second)))){return;}
 let pair=claimManifold(first,second);if(pair==DELETED_PAIR){return;}
 `:`
 let pair=invocation.x; if(pair>=PAIR_CAPACITY) {return;}
 let first=getFirstCollider(pair); let second=getSecondCollider(pair);
 `}
 var previous=manifolds[pair]; ${i?`previous.count=previous.previousCount;`:``} manifolds[pair].count=0u;
 ${r?`manifolds[pair].padding=vec3u(0);`:``}
 ${g?`
 // Only one side can be a static height field. Ignore ordinary mesh triangle offsets.
 let firstTerrain=bodies.colliders[first].padding;let secondTerrain=bodies.colliders[second].padding;
 let revision=max(select(0u,u32(firstTerrain.z),firstTerrain.y<0.0),select(0u,u32(secondTerrain.z),secondTerrain.y<0.0));
 if(previous.terrainRevision!=revision){previous.count=0u;}
 manifolds[pair].terrainRevision=revision;`:``}
 let firstBody=colliderBody(first);let secondBody=colliderBody(second);
 if(bodies.colliders[first].material.w!=0.0 || bodies.colliders[second].material.w!=0.0 || first>=second || firstBody==secondBody || (excludes(first,second)||excludes(second,first)) || (!dynamic(firstBody) && !dynamic(secondBody))) {return;}
 ${r?`manifolds[pair].padding=vec3u(0); if(bodies.colliders[first].shape.w>=2.0 || bodies.colliders[second].shape.w>=2.0){collideExtended(pair,first,second,previous);return;}`:``}
 let difference=colliderPosition(second)-colliderPosition(first);
 let firstSphere=bodies.colliders[first].shape.w==0.0; let secondSphere=bodies.colliders[second].shape.w==0.0;
 var normal=vec3f(0,0,1); var depth=1e20; var faceBody=first; var faceAxis=0u; var edgeContact=false;
 if(firstSphere && secondSphere) {
  let distance=length(difference); depth=bodies.colliders[first].shape.x+bodies.colliders[second].shape.x-distance;
  if(depth < -settings.solver.x) {return;}
  if(distance>0.000001) {normal=difference/distance;}
  let point=colliderPosition(first)+normal*(bodies.colliders[first].shape.x-depth*0.5);
  storeContact(pair,0u,point,normal,depth,previous,first,second); manifolds[pair].count=1u; return;
 }
 if(firstSphere || secondSphere) {
  let sphere=select(second,first,firstSphere); let box=select(first,second,firstSphere);
  let center=colliderLocal(box,colliderPosition(sphere)-colliderPosition(box)); let halfExtent=bodies.colliders[box].shape.xyz;
  var closest=clamp(center,-halfExtent,halfExtent); var delta=center-closest; let distance=length(delta);
  var boxNormal=vec3f(0,0,1);
  if(distance>0.000001) {boxNormal=rotate(colliderRotation(box),delta/distance);depth=bodies.colliders[sphere].shape.x-distance;}
  else {
   let distances=halfExtent-abs(center); var minimumAxis=0u;
   if(distances.y<distances.x) {minimumAxis=1u;} if(distances.z<distances[minimumAxis]) {minimumAxis=2u;}
   var localNormal=vec3f(0); localNormal[minimumAxis]=select(-1.0,1.0,center[minimumAxis]>=0.0);
   closest[minimumAxis]=localNormal[minimumAxis]*halfExtent[minimumAxis]; boxNormal=rotate(colliderRotation(box),localNormal);
   depth=bodies.colliders[sphere].shape.x+distances[minimumAxis];
  }
  if(depth < -settings.solver.x) {return;}
  normal=select(boxNormal,-boxNormal,firstSphere);
  storeContact(pair,0u,colliderPosition(box)+rotate(colliderRotation(box),closest),normal,depth,previous,first,second);
  manifolds[pair].count=1u;return;
 }
 for(var candidate=0u;candidate<15u;candidate++) {
  var direction=vec3f(0); var candidateBody=first; var candidateAxis=candidate;
  if(candidate<3u) {direction=axis(first,candidate);}
  else if(candidate<6u) {candidateBody=second;candidateAxis=candidate-3u;direction=axis(second,candidateAxis);}
  else {direction=cross(axis(first,(candidate-6u)/3u),axis(second,(candidate-6u)%3u));}
  let magnitude=length(direction);if(magnitude<0.0001) {continue;} direction/=magnitude;
  let overlap=extent(first,direction)+extent(second,direction)-abs(dot(difference,direction));
  if(overlap < -settings.solver.x) {return;}
  // Prefer face manifolds over nearly tied edge axes.
  if(overlap<depth-select(0.0,0.001,candidate>=6u)) {
   depth=overlap;normal=select(-direction,direction,dot(difference,direction)>=0.0);
   faceBody=candidateBody;faceAxis=candidateAxis;edgeContact=candidate>=6u;
  }
 }
 if(edgeContact) {
  // Closest points between the two supporting edge segments.
  var firstAxis=0u;var secondAxis=0u;var smallest=1e20;
  for(var horizontal=0u;horizontal<3u;horizontal++) {for(var vertical=0u;vertical<3u;vertical++) {
   let candidate=cross(axis(first,horizontal),axis(second,vertical));let magnitude=length(candidate);
   if(magnitude>0.0001) {let error=1.0-abs(dot(candidate/magnitude,normal));if(error<smallest) {smallest=error;firstAxis=horizontal;secondAxis=vertical;}}
  }}
  let firstDirection=axis(first,firstAxis);let secondDirection=axis(second,secondAxis);
  var firstCenter=support(first,normal);var secondCenter=support(second,-normal);
  firstCenter-=firstDirection*dot(firstCenter-colliderPosition(first),firstDirection);
  secondCenter-=secondDirection*dot(secondCenter-colliderPosition(second),secondDirection);
  let delta=firstCenter-secondCenter;let alignment=dot(firstDirection,secondDirection);let denominator=max(0.00001,1.0-alignment*alignment);
  var firstDistance=clamp((alignment*dot(secondDirection,delta)-dot(firstDirection,delta))/denominator,-bodies.colliders[first].shape[firstAxis],bodies.colliders[first].shape[firstAxis]);
  let secondDistance=clamp(dot(secondDirection,delta)+alignment*firstDistance,-bodies.colliders[second].shape[secondAxis],bodies.colliders[second].shape[secondAxis]);
  firstDistance=clamp(alignment*secondDistance-dot(firstDirection,delta),-bodies.colliders[first].shape[firstAxis],bodies.colliders[first].shape[firstAxis]);
  storeContact(pair,0u,(firstCenter+firstDirection*firstDistance+secondCenter+secondDirection*secondDistance)*0.5,normal,depth,previous,first,second);
  manifolds[pair].count=1u;return;
 }
 // Clip the incident face polygon against the four reference-face side planes.
 let reference=faceBody;let incident=select(first,second,reference==first);
 let referenceNormal=select(-normal,normal,reference==first);
 let referenceCenter=colliderPosition(reference)+referenceNormal*bodies.colliders[reference].shape[faceAxis];
 let contactPatch=clipBoxContact(reference,incident,faceAxis,referenceNormal,settings.solver.x);
 let acceptedCount=contactPatch.count;
 let contactCount=min(4u,acceptedCount);
 for(var index=0u;index<contactCount;index++) {
  let point=contactPatch.points[index*acceptedCount/contactCount];let separation=dot(referenceCenter-point,referenceNormal);
  storeContact(pair,index,point+referenceNormal*separation*0.5,normal,separation,previous,first,second);
 }
 manifolds[pair].count=contactCount;
}
${a?Jt(!!m,h):``}
${(a||c)&&r?`@compute @workgroup_size(1) fn meshCollect(){collectMeshContacts();}`:``}
${s}
${a&&c?`@compute @workgroup_size(1) fn parallelJointWarm(){solveJoints(true);} @compute @workgroup_size(1) fn parallelJointSolve(){solveJoints(false);}`:``}
fn root(body: u32) -> u32 {var current=body;for(var iteration=0u;iteration<BODY_COUNT;iteration++) {let parent=u32(sleepStates[current].z);if(parent==current) {break;}current=parent;}return current;}
@compute @workgroup_size(1) fn solve() {
 ${r&&!c?`collectMeshContacts();`:``}
 // Connected components include dynamic bodies only: a shared static floor must not join islands.
 for(var body=0u;body<BODY_COUNT;body++) {sleepStates[body].z=f32(body);}
 for(var pair=0u;pair<PAIR_CAPACITY;pair++) {
  if(manifolds[pair].count==0u) {continue;}let firstCollider=getFirstCollider(pair);let secondCollider=getSecondCollider(pair);let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);
  if(bodies.bodies[first].motion.x==2.0 && length(velocities[first].xyz)+length(angularVelocities[first].xyz)>0.000001 && dynamic(second)) {sleepStates[second].y=0.0;sleepStates[second].x=0.0;}
  if(bodies.bodies[second].motion.x==2.0 && length(velocities[second].xyz)+length(angularVelocities[second].xyz)>0.000001 && dynamic(first)) {sleepStates[first].y=0.0;sleepStates[first].x=0.0;}
  if(dynamic(first) && dynamic(second)) {let firstRoot=root(first);let secondRoot=root(second);sleepStates[max(firstRoot,secondRoot)].z=f32(min(firstRoot,secondRoot));}
 }
 ${c?`connectJoints();`:``}
 for(var body=0u;body<BODY_COUNT;body++) {sleepStates[body].w=1.0;}
 for(var body=0u;body<BODY_COUNT;body++) {if(dynamic(body) && sleepStates[body].y<0.5) {sleepStates[root(body)].w=0.0;}}
 for(var body=0u;body<BODY_COUNT;body++) {if(dynamic(body) && sleepStates[root(body)].w<0.5) {if(sleepStates[body].y>0.5) {sleepStates[body].x=0.0;}sleepStates[body].y=0.0;}}
 for(var pair=0u;pair<PAIR_CAPACITY;pair++) {
  if(manifolds[pair].count==0u){continue;}
  let firstCollider=getFirstCollider(pair);let secondCollider=getSecondCollider(pair);let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);
  if((sleepStates[first].y>0.5 || !dynamic(first)) && (sleepStates[second].y>0.5 || !dynamic(second))) {continue;}
  for(var slot=0u;slot<manifolds[pair].count;slot++) {
   let contact=manifolds[pair].contacts[slot];let impulse=contact.normal.xyz*contact.impulse.x+contact.tangent.xyz;
   applyImpulse(first,contact.point.xyz,-impulse);applyImpulse(second,contact.point.xyz,impulse);
  }
 }
 ${c?`solveJoints(true);`:``}
 for(var iteration=0u;iteration<ITERATIONS;iteration++) {
  ${c?`solveJoints(false);`:``}
  for(var pair=0u;pair<PAIR_CAPACITY;pair++) {
   let firstCollider=getFirstCollider(pair);let secondCollider=getSecondCollider(pair);let first=colliderBody(firstCollider);let second=colliderBody(secondCollider);
   if((sleepStates[first].y>0.5 || !dynamic(first)) && (sleepStates[second].y>0.5 || !dynamic(second))) {continue;}
   for(var slot=0u;slot<manifolds[pair].count;slot++) {
    var contact=manifolds[pair].contacts[slot];let point=contact.point.xyz;let normal=contact.normal.xyz;
    let relative=pointVelocity(second,point)-pointVelocity(first,point);
    let bias=min(settings.stability.z,settings.stability.y*max(0.0,contact.point.w-settings.solver.x)/settings.gravity.w);
    if(effectiveMass(first,second,point,normal)<=0.0) {continue;}
    let increment=(max(bias,contact.normal.w)-dot(relative,normal))/max(1e-30,effectiveMass(first,second,point,normal));
    let accumulated=max(0.0,contact.impulse.x+increment);let change=accumulated-contact.impulse.x;contact.impulse.x=accumulated;
    applyImpulse(first,point,-normal*change);applyImpulse(second,point,normal*change);
    let tangent=solveFriction(firstCollider,secondCollider,contact,pointVelocity(second,point)-pointVelocity(first,point));
    let tangentChange=tangent-contact.tangent.xyz;contact.tangent=vec4f(tangent,0);
    applyImpulse(first,point,-tangentChange);applyImpulse(second,point,tangentChange);
    manifolds[pair].contacts[slot]=contact;
   }
  }
 }
}
// Exact constant-world-angular-velocity update. This removes the normalized Euler
// phase lag at high spin; torque-free asymmetric-body dynamics remain timestep dependent.
fn advanceOrientation(rotation:vec4f,angular:vec3f)->vec4f {
 let speed=length(angular);let halfAngle=speed*settings.gravity.w*0.5;
 let factor=select(settings.gravity.w*0.5,sin(halfAngle)/max(speed,1e-20),speed>1e-10);
 return normalize(multiplyRotation(vec4f(angular*factor,cos(halfAngle)),rotation));
}
fn finishBody(body:u32) {
  if(!bodyScheduled(body)||bodies.bodies[body].motion.x==0.0 || sleepStates[body].y>0.5) {return;}
  if(bodies.bodies[body].motion.x==2.0) {
   if(targets.entries[body].position.w>0.0) {positions[body]=vec4f(targets.entries[body].position.xyz,positions[body].w);orientations[body]=targets.entries[body].orientation;}
   else {positions[body]=vec4f(positions[body].xyz+velocities[body].xyz*settings.gravity.w,positions[body].w);let rotation=orientations[body];let angular=angularVelocities[body].xyz;orientations[body]=advanceOrientation(rotation,angular);}
   return;
  }
  positions[body]=vec4f(positions[body].xyz+velocities[body].xyz*settings.gravity.w,positions[body].w);
  let rotation=orientations[body];let angular=angularVelocities[body].xyz;
  let inversePrincipalInertia=bodies.bodies[body].inertia.xyz;
  let movableAxes=inversePrincipalInertia>vec3f(0);
  let principal=principalRotation(body);
  let principalAngular=rotate(vec4f(-principal.xyz,principal.w),angular);
  let principalMomentum=principalAngular/select(vec3f(1),inversePrincipalInertia,movableAxes);
  let momentum=rotate(principal,select(vec3f(0),principalMomentum,movableAxes));
  orientations[body]=advanceOrientation(rotation,angular);
  // Preserve world angular momentum as the inertia tensor rotates.
  // Infinite inertia blocks torque response without erasing prescribed spin.
  let preservedSpin=rotate(principalRotation(body),select(principalAngular,vec3f(0),movableAxes));
  angularVelocities[body]=vec4f(inverseInertia(body,momentum)+preservedSpin,0);
  let quiet=length(velocities[body].xyz)<settings.sleep.y && length(angular)<settings.sleep.z;
  sleepStates[body].x=select(0.0,sleepStates[body].x+settings.gravity.w,quiet);
 }
@compute @workgroup_size(1) fn finish() {
 for(var body=0u;body<BODY_COUNT;body++){finishBody(body);}
 for(var body=0u;body<BODY_COUNT;body++) {sleepStates[body].w=1.0;}
 for(var body=0u;body<BODY_COUNT;body++) {if(dynamic(body) && (jointActive(body) || settings.sleep.x<=0.0 || sleepStates[body].x<settings.sleep.x)) {sleepStates[root(body)].w=0.0;}}
 for(var body=0u;body<BODY_COUNT;body++) {
  if(dynamic(body) && sleepStates[root(body)].w>0.5) {sleepStates[body].y=1.0;velocities[body]=vec4f(0,0,0,velocities[body].w);angularVelocities[body]=vec4f(0);}
 }
}
`}function Qt(e,t=0){let n=(e.length-4)/16,r=e[0],i=Math.max(t,r-n),a=new Float32Array(e.buffer,e.byteOffset,e.length),o=[];for(let t=i;t<r;t++){let r=4+t%n*16;o.push({sequence:e[r],step:e[r+1],phase:e[r+2]===0?`begin`:e[r+2]===1?`impact`:`end`,bodies:[e[r+4],e[r+5]],colliders:[e[r+6],e[r+7]],point:[a[r+8],a[r+9],a[r+10]],normalImpulse:a[r+11],normal:[a[r+12],a[r+13],a[r+14]]})}return{sequence:r,step:e[1],dropped:Math.max(0,r-t-n),saturated:e[2]!==0,events:o}}function $t(e,t,n=!1,r){return`
${n?`@group(0) @binding(14) var<storage,read> eventStatistics:array<u32>;`:``}
struct ContactEvent { stamp:vec4u, identifiers:vec4u, point:vec4f, normal:vec4f }
struct EventRing { sequence:u32, step:u32, saturated:u32, reserved:u32, entries:array<ContactEvent,${e}> }
@group(0) @binding(12) var<storage,read_write> contactHistory:array<vec4u>;
@group(0) @binding(13) var<storage,read_write> contactEvents:EventRing;
const CONTACT_END:u32=1u;
const CONTACT_BEGIN:u32=2u;
const CONTACT_IMPACT:u32=4u;
const CONTACT_PROCESS:u32=8u;

fn eventCommit()->bool{
 return ${n?`eventStatistics[1]==0u&&eventStatistics[15]==0u`:`true`};
}
fn contactImpulse(pair:u32)->vec2f{
 var impulse=0.0;var strongest=0u;
 for(var contact=0u;contact<manifolds[pair].count;contact++){
  impulse+=max(0.0,manifolds[pair].contacts[contact].impulse.x);
  if(manifolds[pair].contacts[contact].impulse.x>manifolds[pair].contacts[strongest].impulse.x){strongest=contact;}
 }
 return vec2f(impulse,f32(strongest));
}
fn eventClassify(pair:u32)->u32{
 if(!eventCommit()){return 0u;}
 ${r?`let instance=pair/${r}u;
 if(instance>=INSTANCE_COUNT||atomicLoad(&ensemble[16u+instance*8u+7u])!=0u){return 0u;}`:``}
 let first=getFirstCollider(pair);let second=getSecondCollider(pair);
 if(!colliderScheduled(first)){return 0u;}
 let previous=contactHistory[pair];let hasContact=manifolds[pair].count>0u;
 let same=previous.x==first&&previous.y==second;
 var flags=CONTACT_PROCESS;
 if(previous.z!=0u&&(!hasContact||!same)){flags|=CONTACT_END;}
 if(hasContact){
  if(previous.z==0u||!same){flags|=CONTACT_BEGIN;}
  else if(contactImpulse(pair).x>${t}){flags|=CONTACT_IMPACT;}
 }
 return flags;
}
fn eventCount(flags:u32)->u32{return countOneBits(flags&7u);}
fn emitContact(sequence:u32,step:u32,first:u32,second:u32,phase:u32,point:vec3f,normal:vec3f,impulse:f32){
 let slot=(sequence-1u)%${e}u;
 contactEvents.entries[slot]=ContactEvent(vec4u(sequence,step,phase,0),vec4u(colliderBody(first),colliderBody(second),first,second),vec4f(point,impulse),vec4f(normal,0));
}
fn eventPublish(pair:u32,flags:u32,offset:u32,reservation:vec3u){
 if((flags&CONTACT_PROCESS)==0u){return;}
 let first=getFirstCollider(pair);let second=getSecondCollider(pair);
 if((flags&CONTACT_END)!=0u){
  let sequence=retainedEventSequence(reservation,offset);
  if(sequence!=0u){
   let previous=contactHistory[pair];
   emitContact(sequence,reservation.z,previous.x,previous.y,2u,vec3f(0),vec3f(0),0);
  }
 }
 if((flags&(CONTACT_BEGIN|CONTACT_IMPACT))!=0u){
  let sequence=retainedEventSequence(reservation,offset+select(0u,1u,(flags&CONTACT_END)!=0u));
  if(sequence!=0u){
   let impulse=contactImpulse(pair);
   let contact=manifolds[pair].contacts[u32(impulse.y)];
   let phase=select(1u,0u,(flags&CONTACT_BEGIN)!=0u);
   emitContact(sequence,reservation.z,first,second,phase,contact.point.xyz,contact.normal.xyz,impulse.x);
  }
 }
 contactHistory[pair]=vec4u(first,second,select(0u,1u,manifolds[pair].count>0u),0u);
}
`}async function en(t,n,r,i){let a=t.createBuffer({id:`${n.id}-snapshot`,byteLength:16+r.byteLength,usage:e.MAP_READ|e.COPY_DST});try{let e=t.createCommandEncoder();return e.copyBufferToBuffer({sourceBuffer:n,destinationBuffer:a,size:16}),e.copyBufferToBuffer({sourceBuffer:r,destinationBuffer:a,destinationOffset:16,size:r.byteLength}),t.submit(e.finish()),await a.mapAndReadAsync(e=>{let t=new Uint32Array(e);return i({sequence:t[0],step:t[1],saturated:t[2]!==0},t.subarray(4))})}finally{a.destroy()}}function tn(e){return e.shape.type===`sphere`||e.shape.type===`box`}function nn(e){let t=e?2**Math.ceil(Math.log2(e)):0;return{leafCapacity:t,nodeCount:Math.max(0,t*2-1)}}function rn(e){if(!e)return 0;let{leafCapacity:t,nodeCount:n}=nn(e);return e*24+n*32+t*4+8}function an(e,t){let n=[],r=[],i=[1/0,1/0,1/0],a=[-1/0,-1/0,-1/0];for(let[o,s]of e.entries()){if(!tn(s)){r.push(o);continue}let e=t[s.body],c=s.position?Y(X(e.orientation),s.position):[0,0,0],l=e.position.map((e,t)=>e+c[t]);for(let e=0;e<3;e++)i[e]=Math.min(i[e],l[e]),a[e]=Math.max(a[e],l[e]);n.push({index:o,center:l,key:0})}for(let e of n)for(let t=0;t<3;t++){let n=a[t]-i[t],r=n>0?Math.floor((e.center[t]-i[t])/n*1023):0;for(let n=0;n<10;n++)e.key|=(r>>n&1)<<3*n+t}n.sort((e,t)=>e.key-t.key);let o=Uint32Array.from([...n.map(e=>e.index),...r]),s=new Uint32Array(o.length);for(let[e,t]of o.entries())s[t]=e;return{indices:o,ranks:s,indexedCount:n.length}}function on(e){return`
@group(0) @binding(24) var<storage,read_write> sourceMinima:array<f32>;
@group(0) @binding(25) var<storage,read_write> sourceMaxima:array<f32>;
@group(0) @binding(30) var<storage,read> batchCommands:array<Query>;

@compute @workgroup_size(64) fn gatherCastBounds(@builtin(global_invocation_id) invocation:vec3u){
 let row=invocation.x;
 if(row>=${e}u){return;}
 let largest=0x1.fffffep127f;
 var lower=vec3f(largest);
 var upper=vec3f(-largest);
 if(row<batchCommands[0].settings.y){
  let collider=querySelection[row];
  let center=colliderPosition(collider);
  let shape=bodies.colliders[collider].shape;
  var extent=vec3f(shape.x);
  if(shape.w==1.0){extent=shapeWorldExtent(collider);}
  // Cover float32 pose and slab arithmetic, including the narrow phase's
  // near-tangent sphere sweep tolerance.
  let padding=max(vec3f(1e-7),(abs(center)+extent)*2e-6);
  lower=center-extent-padding;
  upper=center+extent+padding;
  if(!all(abs(lower)<=vec3f(largest))||!all(abs(upper)<=vec3f(largest))){
   lower=vec3f(-largest);
   upper=vec3f(largest);
  }
 }
 for(var coordinate=0u;coordinate<3u;coordinate++){
  sourceMinima[row*3u+coordinate]=lower[coordinate];
  sourceMaxima[row*3u+coordinate]=upper[coordinate];
 }
}
`}function sn(t,{id:r,source:i,layout:a,buffers:s,indexedCount:c}){let l=new n(t,{id:r}),u=Object.fromEntries(Object.entries(s).map(([e,t])=>[e,l.importBuffer({id:e,byteLength:t.byteLength,usage:t.usage},t)])),{leafCapacity:d,nodeCount:f}=nn(c);function p(t,n,r){let i=n===`float32x3`?12:n===`uint32x2`?8:4;return l.createDataView(l.createTransientBuffer({id:t,byteLength:r*i,usage:e.STORAGE}),{format:n,length:r})}let m=new j({id:r,leafCapacity:d,minima:p(`source-minima`,`float32x3`,c),maxima:p(`source-maxima`,`float32x3`,c),nodeMinima:p(`node-minima`,`float32x3`,f),nodeMaxima:p(`node-maxima`,`float32x3`,f),nodeChildren:p(`children`,`uint32x2`,f),leafIds:p(`leaf-ids`,`uint32`,d),count:p(`count`,`uint32`,1),overflow:p(`overflow`,`uint32`,1)});function h(e,n,i,s,c){let u=[...a,{name:`sourceMinima`,group:0,location:24,type:`storage`},{name:`sourceMaxima`,group:0,location:25,type:`storage`},{name:`nodeMinima`,group:0,location:26,type:`read-only-storage`},{name:`nodeMaxima`,group:0,location:27,type:`read-only-storage`}].filter(e=>e.name in i);l.addComputePass({id:`${r}-${e}`,resources:Object.entries(i).map(([e,t])=>({buffer:t,usage:s.includes(e)?`storage-read-write`:`storage-read`})),compile:()=>{let a=new o(t,{id:`${r}-${e}`,source:n,entryPoint:e,shaderLayout:{bindings:u}});return{encode:({computePass:e,getBuffer:t,parameters:n})=>a.dispatch(e,{bindings:Object.fromEntries(Object.entries(i).map(([e,n])=>[e,t(n)])),x:c??n}),destroy:()=>a.destroy()}}})}let{batchResults:g,..._}=u;return h(`gatherCastBounds`,i+on(c),{..._,sourceMinima:m.minima.buffer,sourceMaxima:m.maxima.buffer},[`sourceMinima`,`sourceMaxima`],Math.ceil(c/64)),l.add(m),h(`castBatch`,i+St(d),{...u,nodeMinima:m.nodeMinima.buffer,nodeMaxima:m.nodeMaxima.buffer},[`batchResults`]),l.compile()}var cn=class{worldOrigin=[0,0,0];id;count;timeStep;colliderCount;colliderStorageCount;broadPhase;solver;maximumPairs;poseMatrices=null;poseBounds=null;encodePosePublication;positions=null;orientations=null;velocities=null;angularVelocities=null;sleepStates=null;contactEvents=null;triggerHistory=null;contactHistory=null;triggerSnapshotRead=null;contactSnapshotRead=null;triggerEvents=null;triggerCursor=0;triggerRead=null;eventCursor=0;eventRead=null;queryComputation=null;queryReduction=null;batchCast=null;batchCastIndex=null;batchCastOrder=null;batchCastIndexEstimate;batchCastCommands=null;batchCastResults=null;vehicles;multiSurfaceVehicles;vehiclesPerInstance;vehicleBuffer=null;querySettings=null;querySelection=null;queryOutput=null;queryPending=!1;targets=null;simulationStatistics=null;colliders;bodyColliderStarts;ensembleTerrainSlots;props;ownedBuffers=[];allocationPlan;ensembleBuffer=null;heightFieldSlots=new Map;terrainRevision=1;terrainWake=null;terrainAtlas;terrainAtlasWord=0;terrainGeometryWord=0;ensembleResetOrigin;ensembleReset;initialEnsembleBodies;manifolds=null;meshTasks=null;parallelState=null;parallelDispatch=null;device=null;control=null;invalidation=null;controlSettings=null;destroyed=!1;colliderShapeScales=new Map;gpuCheckpoints=new Set;broadPhaseCounters=null;constructor(e){let t=e.queryBatchCapacity??0;if(!Number.isSafeInteger(t)||t<0||t>65535||t>0&&!e.enableQueries||e.queryBatchIndex&&t===0)throw Error(`Invalid collision cast batch capacity`);for(let t of[e.linearDamping??0,e.angularDamping??0])if(!Number.isFinite(t)||t<0)throw Error(`Invalid damping`);if(e.publicationBounds&&(e.publicationBounds.length!==e.bodies.length||e.publicationBounds.some(e=>e.some(e=>e.length!==3||!e.every(e=>Number.isFinite(Math.fround(e))))||e[0].some((t,n)=>t>e[1][n]))))throw Error(`Invalid publication bounds`);if(this.id=e.id??`gpu-rigid-body-world`,this.count=e.bodies.length,this.solver=e.solver??`ordered`,![`ordered`,`parallel`].includes(this.solver))throw Error(`Invalid rigid-body solver`);if(![`scalar`,`block`].includes(e.parallelContactSolver??`scalar`))throw Error(`Invalid parallel contact solver`);Dt(e.joints??[],e.bodies,this.solver);let n=e.bodies.reduce((e,t)=>e+(t.colliders?.length??1),0);this.broadPhase=e.broadPhase??(Math.max(this.count,n)>128?`hierarchical-grid`:`all-pairs`),this.timeStep=e.timeStep??1/120;let r=e.iterations??16;if([e.warmStartFactor??1,e.penetrationRecoveryFraction??.15,e.parallelRelaxation??1].some(e=>!Number.isFinite(e)||e<0||e>1)||e.parallelRelaxation===0||!Number.isFinite(e.maximumRecoverySpeed??2)||(e.maximumRecoverySpeed??2)<0)throw Error(`Invalid rigid-body stability settings`);if(e.failurePolicy&&![`report`,`rollback`].includes(e.failurePolicy))throw Error(`Invalid failure policy`);let i=e.eventCapacity??0;if(!Number.isInteger(i)||i<0||i>65536||!Number.isFinite(e.impactImpulseThreshold??1)||(e.impactImpulseThreshold??1)<0)throw Error(`Invalid contact event settings`);let a=e.maximumMeshTraversalTestsPerPair??65536;if(!Number.isInteger(a)||a<1||a>1048576)throw Error(`Invalid mesh traversal budget`);let o=e.maximumCandidateTestsPerCollider??4096;if(!Number.isInteger(o)||o<1||o>65535)throw Error(`Invalid rigid-body traversal budget`);if(this.count<1||this.count>(this.broadPhase===`all-pairs`?128:65535)||!(this.timeStep>0)||!Number.isFinite(this.timeStep)||!Number.isInteger(r)||r<1||r>64)throw Error(`Invalid rigid-body capacity or timestep`);let s=[];for(let[t,n]of e.bodies.entries()){if(!Number.isFinite(n.mass??1)||(n.mass??1)<0)throw Error(`Invalid rigid body mass`);if(n.shape?n.colliders!==void 0:n.colliders===void 0)throw Error(`Supply shape or colliders`);let e=n.colliders??(n.shape?[{shape:n.shape}]:[]);for(let r of e){if(r.shape.type===`height-field`&&(n.mode??(n.mass===0?`static`:`dynamic`))!==`static`)throw Error(`Height fields require static bodies`);let e=Xe(r.shape);if(!Number.isFinite(e.volume)||!e.center.every(Number.isFinite)||!e.tensor.every(Number.isFinite))throw Error(`Invalid shape properties`);if((r.shape.type===`convex-hull`||r.shape.type===`triangle-mesh`)&&n.mode!==`static`&&n.mass!==0&&(!(e.volume>0)||(r.shape.type===`convex-hull`||r.shape.type===`triangle-mesh`)&&!r.shape.geometry.closed))throw Error(`Dynamic meshes require closed positive-volume geometry`);if(X(r.orientation),!(r.position??[]).every(Number.isFinite))throw Error(`Invalid collider position`);let i=r.material;if([i?.staticFriction??.6,i?.dynamicFriction??.6,i?.restitution??.1].some(e=>!Number.isFinite(e)||e<0)||(i?.restitution??.1)>1)throw Error(`Invalid collider material`);s.push({...r,body:t})}if(X(n.orientation),X(n.inertiaOrientation),n.inertiaOrientation&&!n.inertiaDiagonal)throw Error(`Inertia orientation requires diagonal`);if(!(n.centerOfMass??[]).every(Number.isFinite)||(n.inertiaDiagonal??[]).some(e=>!Number.isFinite(e)||e<0)||!Number.isFinite(n.gravityFactor??1))throw Error(`Invalid mass properties`);if(![...n.position,...n.velocity??[],...n.angularVelocity??[],...n.orientation??[]].every(Number.isFinite)||!Number.isFinite(n.friction??.6)||(n.friction??.6)<0||!Number.isFinite(n.restitution??.1)||(n.restitution??.1)<0||(n.restitution??.1)>1)throw Error(`Invalid rigid body`)}if(!(e.gravity??[0,0,-9.81]).every(Number.isFinite)||[e.contactSlop??.002,e.contactMatchDistance??.05,e.restitutionThreshold??.5,e.sleepAfter??.5,e.sleepLinearSpeed??.04,e.sleepAngularSpeed??.04].some(e=>!Number.isFinite(e)||e<0))throw Error(`Invalid rigid-body settings`);if(s.length>(this.broadPhase===`all-pairs`?128:65535))throw Error(`Rigid-body collider capacity exceeded`);for(let e of s)if(e.excludedColliders?.some(e=>!Number.isInteger(e)||e<0||e>=s.length))throw Error(`Invalid collider filter`);if(e.collisionPartitionSize!==void 0&&(!Number.isSafeInteger(e.collisionPartitionSize)||e.collisionPartitionSize<1||!s.length||s.length%e.collisionPartitionSize!==0||e.joints?.length||e.continuous||e.triggers?.length))throw Error(`Invalid collision partitions`);if(e.ensembleBodiesPerInstance!==void 0&&(!Number.isSafeInteger(e.ensembleBodiesPerInstance)||e.ensembleBodiesPerInstance<1||this.count%e.ensembleBodiesPerInstance!==0||!e.collisionPartitionSize||this.count/e.ensembleBodiesPerInstance!==s.length/e.collisionPartitionSize||this.solver!==`parallel`||this.broadPhase!==`hierarchical-grid`))throw Error(`Invalid ensemble scheduling layout`);if(this.colliderCount=s.length,this.colliderStorageCount=Math.max(1,s.length),s.length||s.push({body:0,shape:{type:`box`,halfExtents:[0,0,0]}}),this.maximumPairs=this.broadPhase===`all-pairs`?this.colliderStorageCount*this.colliderStorageCount:e.maximumPairs??2**Math.ceil(Math.log2(Math.max(64,this.colliderStorageCount*16))),![`all-pairs`,`hierarchical-grid`].includes(this.broadPhase)||!Number.isSafeInteger(this.maximumPairs)||this.maximumPairs<1||this.maximumPairs>1073741824||this.broadPhase===`hierarchical-grid`&&this.maximumPairs&this.maximumPairs-1)throw Error(`Invalid rigid-body pair capacity`);let c=e.ensemblePairsPerInstance;if(c!==void 0&&(!e.ensembleBodiesPerInstance||e.failurePolicy!==`rollback`||!Number.isSafeInteger(c)||c<1||c*(this.count/e.ensembleBodiesPerInstance)>this.maximumPairs||c&c-1))throw Error(`Invalid ensemble instance contact capacity`);if(e.continuous){if(e.failurePolicy!==`rollback`||!Number.isInteger(e.continuous.maximumImpacts??4)||(e.continuous.maximumImpacts??4)<1||(e.continuous.maximumImpacts??4)>16||![`sphere-static`,`convex`].includes(e.continuous.mode??`sphere-static`)||!Number.isSafeInteger(e.continuous.maximumCandidates??this.maximumPairs)||(e.continuous.maximumCandidates??this.maximumPairs)<1||(e.continuous.maximumCandidates??this.maximumPairs)>1073741824||e.continuous.mode===`convex`&&(e.joints?.length||s.some(e=>[`plane`,`triangle-mesh`,`height-field`].includes(e.shape.type))))throw Error(`Invalid continuous settings`);for(let t of e.continuous.bodies){let n=e.bodies[t],r=s.filter(e=>e.body===t);if(!Number.isInteger(t)||!n||(n.mode??((n.mass??1)===0?`static`:`dynamic`))!==`dynamic`||n.mass===0||r.length!==1||r[0].isTrigger||e.continuous.mode!==`convex`&&r[0].shape.type!==`sphere`||e.continuous.mode!==`convex`&&(r[0].position??[0,0,0]).some((e,t)=>e!==(n.centerOfMass??[0,0,0])[t]))throw Error(`Invalid continuous body geometry`)}}if(e.triggers?.length){if(e.failurePolicy!==`rollback`||!Number.isInteger(e.triggerEventCapacity??256)||(e.triggerEventCapacity??256)<1||(e.triggerEventCapacity??256)>65536)throw Error(`Invalid trigger settings`);zt(e.triggers,s)}let l=structuredClone({colliders:s,props:e});if(this.props=l.props,this.colliders=l.colliders,this.batchCastIndexEstimate=this.props.queryBatchIndex&&this.colliderCount?rn(this.colliders.filter(tn).length):0,this.ensembleTerrainSlots=new Set(this.props.ensembleTerrainSlots),this.ensembleTerrainSlots.size&&(!this.props.ensembleBodiesPerInstance||[...this.ensembleTerrainSlots].some(e=>this.colliders[e]?.shape.type!==`height-field`)))throw Error(`Invalid ensemble terrain slots`);this.props.ensembleTerrainAtlas&&(this.terrainAtlas=new lt(this.props.ensembleTerrainAtlas,Array.from(this.ensembleTerrainSlots,e=>{let t=this.colliders[e].shape;if(t.type!==`height-field`)throw Error(`Invalid ensemble terrain slot`);return{collider:e,width:t.field.width,height:t.field.height}}))),this.bodyColliderStarts=new Uint32Array(this.count+1);let u=0;for(let e=0;e<this.count;e++)for(this.bodyColliderStarts[e]=u;this.colliders[u]?.body===e;)u++;if(this.bodyColliderStarts[this.count]=u,this.props.vehicle&&this.props.vehicles)throw Error(`Choose vehicle or vehicles`);this.vehicles=this.props.vehicles??(this.props.vehicle?[this.props.vehicle]:[]),this.multiSurfaceVehicles=this.vehicles.some(e=>e.additionalTerrainColliders?.length);let d=e.ensembleBodiesPerInstance,f=e.collisionPartitionSize;if(this.vehiclesPerInstance=d?this.vehicles.length/(this.count/d):0,!Number.isInteger(this.vehiclesPerInstance))throw Error(`Invalid ensemble vehicle layout`);let p=new Set;for(let[e,t]of this.vehicles.entries()){let n=d?Math.floor(e/this.vehiclesPerInstance):0,r=[t.terrainCollider,...t.additionalTerrainColliders??[]],i=this.props.bodies[t.chassis];if(!i||p.has(t.chassis)||r.length>4||new Set(r).size!==r.length||r.some(e=>{let t=this.colliders[e];return!(t&&this.props.bodies[t.body])||t.isTrigger||this.getBodyMode(t.body)!==`static`||d&&Math.floor(e/f)!==n})||(i.mode??(i.mass===0?`static`:`dynamic`))!==`dynamic`||t.wheels.length!==4||d&&Math.floor(t.chassis/d)!==n||![t.radius,t.travel,t.springRate,t.wheelInertia].every(e=>Number.isFinite(e)&&e>0)||![t.damping,t.grip,t.motorTorque,t.brakeTorque].every(e=>Number.isFinite(e)&&e>=0)||t.steeringWheelbase!==void 0&&(!Number.isFinite(Math.fround(t.steeringWheelbase))||t.steeringWheelbase<=0)||!Number.isFinite(Math.fround(t.antiRollRate??0))||(t.antiRollRate??0)<0||t.slipGain!==void 0&&(t.slipGain.length!==2||!t.slipGain.every(e=>Number.isFinite(Math.fround(e))&&e>=0))||t.wheels.some(e=>e.mount.length!==3||!e.mount.every(Number.isFinite)))throw Error(`Invalid vehicle configuration`);p.add(t.chassis)}e.ensembleBodiesPerInstance&&(this.initialEnsembleBodies=this.props.bodies.slice(0,e.ensembleBodiesPerInstance))}getVehicleByteLength(){return this.vehicles.length*(512+(this.multiSurfaceVehicles?16:0))}getStorageLayout(){let e=dt(this.colliders,!!this.props.ensembleBodiesPerInstance,this.ensembleTerrainSlots,!!this.terrainAtlas),t=e.geometry.length+(this.terrainAtlas?.wordLength??0);if(this.terrainAtlas&&t>=2**26)throw Error(`Terrain atlas exceeds address capacity`);let n=this.broadPhase===`hierarchical-grid`,r=this.colliders.some(e=>e.shape.type!==`sphere`&&e.shape.type!==`box`||e.isTrigger&&e.shape.type!==`sphere`),i=this.solver===`parallel`,a={packed:e,sparse:n,extended:r,parallel:i,...At(this.count,this.colliderStorageCount,this.maximumPairs,t,n,r,i,this.props.eventCapacity??0,this.props.enableQueries??!1,this.props.failurePolicy===`rollback`,!!this.props.continuous,this.props.joints?.length??0,this.props.ensembleBodiesPerInstance?this.count/this.props.ensembleBodiesPerInstance:0,!!this.props.ensemblePairsPerInstance,this.props.queryBatchCapacity)};if(this.vehicles.length){let e=this.getVehicleByteLength();a.buffers.push({name:`vehicle`,byteLength:e,uniform:!1}),this.props.failurePolicy===`rollback`&&a.buffers.push({name:this.vehiclesPerInstance?`checkpoint-vehicles`:`checkpoint-7`,byteLength:this.vehiclesPerInstance?this.vehicles.length*512:e,uniform:!1})}this.props.continuous?.mode===`convex`&&(a.buffers=a.buffers.filter(e=>e.name!==`continuous-previous`),a.buffers.push({name:`continuous-dispatch`,byteLength:16,uniform:!1}),a.buffers.push({name:`continuous-work`,byteLength:64+2**Math.ceil(Math.log2(Math.max(1,this.colliders.length)))*32+this.count*64+(this.props.continuous.maximumCandidates??this.maximumPairs)*48,uniform:!1})),(this.props.publicationBounds||this.props.publishPoses)&&a.buffers.push({name:`pose-metadata`,byteLength:this.count*48,uniform:!1},{name:`pose-matrices`,byteLength:this.count*64,uniform:!1},{name:`pose-bounds`,byteLength:this.count*32,uniform:!1});let o=this.props.triggers?.length?zt(this.props.triggers,this.colliders):void 0;return o&&a.buffers.push({name:`trigger-previous`,byteLength:this.colliderStorageCount*16,uniform:!1},{name:`trigger-groups`,byteLength:o.groups.byteLength,uniform:!1},{name:`trigger-pairs`,byteLength:o.pairs.byteLength,uniform:!1},{name:`trigger-samples`,byteLength:Math.max(1,o.count)*16,uniform:!1},{name:`trigger-history`,byteLength:Math.max(1,o.count)*16,uniform:!1},{name:`trigger-events`,byteLength:16+(this.props.triggerEventCapacity??256)*32,uniform:!1}),this.props.ensembleBodiesPerInstance&&a.buffers.push({name:`ensemble`,byteLength:(16+9*this.count/this.props.ensembleBodiesPerInstance)*4,uniform:!1}),this.props.ensembleBodiesPerInstance&&a.buffers.push({name:`ensemble-buckets`,byteLength:(2**Math.ceil(Math.log2(Math.max(1,this.colliderStorageCount*2)))+this.colliderStorageCount+2)*4,uniform:!1}),{...a,triggerLayout:o}}initializeEnsembleReset(){if(!this.device||!this.ensembleBuffer||this.destroyed)throw Error(`World has no ensemble scheduler`);return this.ensembleResetOrigin??=this.origin,this.ensembleReset??=it(this.device,this.id,this.ownedBuffers,this.count,this.props.ensembleBodiesPerInstance,this.props.collisionPartitionSize,this.maximumPairs,this.vehiclesPerInstance,this.ensembleTerrainSlots,this.props.ensemblePairsPerInstance),this.ensembleReset.byteLength}resetEnsembleInstance(e){if(this.assertEnsembleInstance(e),!this.ensembleReset)throw Error(`Ensemble reset image unavailable`);let t=e*this.props.ensembleBodiesPerInstance,n=e*this.props.collisionPartitionSize,r=n,i=this.initialEnsembleBodies.map(e=>{let{shape:t,colliders:i,...a}=e,o=e=>{let t=r++,{body:i,...a}=this.colliders[t];return this.ensembleTerrainSlots.has(t)?a:{...e,shape:e.shape.type===`convex-hull`||e.shape.type===`triangle-mesh`?a.shape:e.shape,excludedColliders:e.excludedColliders?.map(e=>e+n)}};return t&&!this.ensembleTerrainSlots.has(r)?{...e,shape:o({shape:t}).shape}:{...a,colliders:(i??[{shape:t}]).map(o)}}),a=this.props.bodies;a.splice(t,i.length,...i),this.restoreColliderDefinitions(t,t+i.length);let o=this.ownedBuffers.find(e=>e.id===`${this.id}-bodies`);for(let e=n;e<r;e++){if(this.colliderShapeScales.delete(e),!this.ensembleTerrainSlots.has(e))continue;let t=this.colliders[e],n=a[t.body].centerOfMass??[0,0,0];o.write(new Float32Array((t.position??[0,0,0]).map((e,t)=>e-n[t])),this.count*48+e*96+16)}if(this.ensembleReset.reset(e,this.origin.map((e,t)=>e-this.ensembleResetOrigin[t])),this.ensembleBuffer.write(new Uint32Array([0,0,0,0,1,1,0]),(16+e*8+1)*4),this.encodePosePublication){let e=this.device.createCommandEncoder();this.encodePosePublication(e),this.device.submit(e.finish())}}wakeEnsembleInstance(e){this.assertEnsembleInstance(e),this.ensembleBuffer.write(new Uint32Array([1]),(16+e*8+6)*4),this.sleepStates.write(new Uint32Array(this.props.ensembleBodiesPerInstance*4),e*this.props.ensembleBodiesPerInstance*16)}setEnsembleActive(e,t){this.assertEnsembleInstance(e),this.ensembleBuffer.write(new Uint32Array([+!!t]),(16+e*8)*4)}async readEnsembleState(){if(!this.ensembleBuffer||this.destroyed)throw Error(`World has no ensemble scheduler`);return new Uint32Array((await this.ensembleBuffer.readAsync()).buffer)}async readEnsembleWork(){if(!this.ensembleBuffer||!this.targets||this.destroyed)throw Error(`World has no ensemble scheduler`);let e=this.ownedBuffers.find(e=>e.id===`${this.id}-ensemble-buckets`),t=2**Math.ceil(Math.log2(Math.max(1,this.colliderStorageCount*2))),[n,r,i]=await Promise.all([this.ensembleBuffer.readAsync(0,4),this.targets.readAsync(this.count*32+20,12),e.readAsync(t*4,4)]),a=new Uint32Array(n.buffer)[0],[o,s,c]=new Uint32Array(r.buffer),l=a*this.props.ensembleBodiesPerInstance;return{activeInstances:a,activeBodies:l,touchedBuckets:new Uint32Array(i.buffer)[0],visitedContacts:s,claimedContacts:c,journaledContacts:o,bodySnapshotBytes:l*80,vehicleSnapshotBytes:a*this.vehiclesPerInstance*512,contactSnapshotBytes:o*416,allocatorSnapshotBytes:(8+a*2+o*3)*4,residentInstances:this.count/this.props.ensembleBodiesPerInstance,residentBodies:this.count,contactCapacity:this.maximumPairs}}assertEnsembleInstance(e){if(!this.ensembleBuffer||this.destroyed||!Number.isSafeInteger(e)||e<0||e>=this.count/this.props.ensembleBodiesPerInstance)throw Error(`Invalid ensemble instance`)}getCapacityInfo(){let e=this.allocationPlan?this.allocationPlan.map(e=>({...e})):this.getStorageLayout().buffers;return{bodyCount:this.count,colliderCount:this.colliderCount,maximumPairs:this.maximumPairs,pairWorkgroups:Math.ceil(this.maximumPairs/64),buffers:e,queryIndexScratchBytes:this.batchCastIndex?.stats.physicalTransientResourceBytes??this.batchCastIndexEstimate,ownedBufferBytes:e.reduce((e,t)=>e+t.byteLength,0)}}addToGraph(n,r){if(r&&((r.colliders?this.count>1024:this.count>16)||this.colliders.length!==this.count||this.colliders.some((e,t)=>e.body!==t||e.shape.type!==`box`||e.isTrigger)||this.props.failurePolicy===`rollback`||this.props.ensembleBodiesPerInstance||r.tree.timeStep!==this.timeStep))throw Error(`Unsupported articulation world`);if(this.device||this.destroyed)throw Error(`Rigid-body world already attached or destroyed`);let{packed:i,sparse:a,extended:o,parallel:s,geometryOffset:c,pairOffset:l,diagnosticOffset:u,metadataLength:d,parallelByteLength:f,triggerLayout:p,buffers:m}=this.getStorageLayout();if(Math.ceil(this.maximumPairs/64)>n.device.limits.maxComputeWorkgroupsPerDimension)throw Error(`Rigid-body pair dispatch exceeds device limits`);if(this.props.continuous?.mode===`convex`&&Math.max(Math.ceil((this.props.continuous.maximumCandidates??this.maximumPairs)/64),Math.ceil(2**Math.ceil(Math.log2(Math.max(1,this.colliders.length)))/64))>n.device.limits.maxComputeWorkgroupsPerDimension)throw Error(`Continuous candidate dispatch exceeds device limits`);if(!this.vehiclesPerInstance&&this.vehicles.length>n.device.limits.maxComputeWorkgroupsPerDimension)throw Error(`Vehicle dispatch exceeds device limits`);for(let e of m){let t=e.uniform?n.device.limits.maxUniformBufferBindingSize:n.device.limits.maxStorageBufferBindingSize;if(e.byteLength>Math.min(n.device.limits.maxBufferSize,t))throw Error(`Rigid-body ${e.name} storage exceeds device limits`)}if((this.props.queryBatchCapacity??0)>n.device.limits.maxComputeWorkgroupsPerDimension)throw Error(`Collision cast batch exceeds device dispatch limits`);this.allocationPlan=m,this.device=n.device;let h=(t,r,i=!1)=>{let a=n.device.createBuffer({id:`${this.id}-${t}`,...typeof r==`number`?{byteLength:r}:{data:r},usage:(i?e.UNIFORM:e.STORAGE)|e.COPY_DST|e.COPY_SRC|([`targets`,`parallel-dispatch`,`continuous-dispatch`,`ensemble`].includes(t)?e.INDIRECT:0)});return this.ownedBuffers.push(a),a},g=new Float32Array(this.count*4),_=new Float32Array(this.count*4),v=new Float32Array(this.count*4),y=new Float32Array(this.count*4),b=a?{maximumPairs:this.maximumPairs,pairOffset:l-c,diagnosticOffset:u-c}:void 0,x=new Float32Array(d);if(x.set(i.geometry,c),this.terrainAtlas){this.terrainGeometryWord=c,this.terrainAtlasWord=c+i.geometry.length;let{wordsByCollider:e,uploads:t}=this.terrainAtlas.bind(Array.from(i.atlasFields,([e,t])=>({collider:e,data:new Float32Array(t.data)})));for(let{word:e,data:n}of t)x.set(n,this.terrainAtlasWord+e);for(let[t,n]of e){let e=i.atlasFields.get(t),r=(i.geometry.length+n)/4,a=i.shapes[t];a.padding[0]=r,a.padding[3]=e.triangleCount,a.policies[0]=r+e.nodeOffset,a.policies[1]=e.nodeCount}}this.heightFieldSlots=new Map(Array.from(i.heightFields,([e,t])=>[e,(c+t*4)*4]));let S=Array.from({length:this.count},()=>[]);if(this.colliderCount)for(let e of this.colliders)S[e.body].push(e);for(let[e,t]of this.props.bodies.entries()){let n=t.mass??1,r=t.mode??(n===0?`static`:`dynamic`),i=t.centerOfMass??[0,0,0],a=X(t.orientation),o=Y(a,i);g.set([...t.position.map((e,t)=>e+o[t]),t.shape?.type===`sphere`?t.shape.radius:0],e*4),_.set(a,e*4),v.set([...r===`static`?[0,0,0]:t.velocity??[0,0,0],r===`dynamic`&&n?1/n:0],e*4),y.set(r===`static`?[0,0,0]:t.angularVelocity??[0,0,0],e*4);let s=ft(n,S[e],i),c=t.inertiaDiagonal??s.diagonal,l=X(t.inertiaOrientation??(t.inertiaDiagonal?void 0:s.orientation));x.set([...c.map(e=>r===`dynamic`&&e?1/e:0),i[0],...l,r===`static`?0:r===`dynamic`?1:2,t.gravityFactor??1,i[1],i[2]],e*12)}let C=[`average`,`minimum`,`maximum`,`multiply`];for(let[e,t]of this.colliders.entries()){let n=this.props.bodies[t.body],r=t.material,a=n.centerOfMass??[0,0,0],o=(t.position??[0,0,0]).map((e,t)=>e-a[t]),s=i.shapes[e];x.set([...s.dimensions,...o,t.body,...X(t.orientation),r?.restitution??n.restitution??.1,r?.staticFriction??n.friction??.6,r?.dynamicFriction??n.friction??.6,+!!t.isTrigger,r?.restitutionCombine?C.indexOf(r.restitutionCombine):4,r?.frictionCombine?C.indexOf(r.frictionCombine):4,...s.policies,s.padding[0],s.padding[1],this.ensembleTerrainSlots.has(e)?1:s.padding[2],s.padding[3]],this.count*12+e*24)}let w=this.count*12+this.colliderStorageCount*24;for(let[e,t]of i.filters.entries())x.set(t,w+e*2);this.positions=h(`positions`,g),this.orientations=h(`orientations`,_),this.velocities=h(`velocities`,v),this.angularVelocities=h(`angular-velocities`,y),this.sleepStates=h(`sleep`,this.count*16),this.targets=h(`targets`,this.props.ensembleBodiesPerInstance?wt(this.count,this.count/this.props.ensembleBodiesPerInstance,this.maximumPairs,!!this.props.ensemblePairsPerInstance).byteLength:Math.ceil((this.count*32+(a?32+this.maximumPairs*8:16))/16)*16+(this.props.joints?.length??0)*176);for(let[e,t]of(this.props.joints??[]).entries())this.targets.write(kt(t),this.getJointStateOffset()+e*176);this.manifolds=h(`manifolds`,this.maximumPairs*416),o&&(this.meshTasks=h(`mesh-tasks`,3145744));let T=h(`bodies`,x);a&&(this.broadPhaseCounters={buffer:T,byteOffset:u*4});let E=h(`settings`,new Float32Array([...this.props.gravity??[0,0,-9.81],this.timeStep,this.props.contactSlop??.002,0,this.props.restitutionThreshold??.5,this.props.contactMatchDistance??.05,this.props.sleepAfter??.5,this.props.sleepLinearSpeed??.04,this.props.sleepAngularSpeed??.04,0,this.props.warmStartFactor??1,this.props.penetrationRecoveryFraction??.15,this.props.maximumRecoverySpeed??2,this.props.parallelRelaxation??1]),!0);if(s&&(this.parallelState=h(`parallel-state`,f),this.parallelDispatch=h(`parallel-dispatch`,48)),this.props.ensembleBodiesPerInstance){let e=this.count/this.props.ensembleBodiesPerInstance,t=new Uint32Array(16+e*9);for(let n=0;n<e;n++)t[16+n*8]=1,t[16+n*8+5]=1;this.ensembleBuffer=h(`ensemble`,t)}let D={settings:E,positions:this.positions,orientations:this.orientations,velocities:this.velocities,angularVelocities:this.angularVelocities,bodies:T,manifolds:this.manifolds,sleepStates:this.sleepStates,targets:this.targets,...this.meshTasks?{meshTasks:this.meshTasks}:{},...this.parallelState?{parallelState:this.parallelState,parallelDispatch:this.parallelDispatch}:{},...a?{minima:h(`minima`,this.colliderStorageCount*12),maxima:h(`maxima`,this.colliderStorageCount*12)}:{}},O={...D,...this.ensembleBuffer?{ensemble:this.ensembleBuffer}:{}},k=Object.entries(O).map(([t,r],i)=>({name:t,buffer:r,location:t===`ensemble`?28:t===`parallelDispatch`?27:t===`parallelState`?26:t===`minima`?24:t===`maxima`?25:i>=8?i+1:i,resource:n.importBuffer({id:`${this.id}-${t}`,byteLength:r.byteLength,usage:i===0?e.UNIFORM:e.STORAGE|e.COPY_SRC|([`targets`,`parallelDispatch`,`ensemble`].includes(t)?e.INDIRECT:0)},r)})),A={attributes:[],bindings:k.map(({name:e,location:t})=>{let n={name:e,location:t,group:0};return t===0?{...n,type:`uniform`}:{...n,type:e===`bodies`?`read-only-storage`:`storage`}})},j=a?h(`object-attributes`,Uint32Array.from(this.colliders,e=>{let t=this.props.bodies[e.body],n=t.mode??((t.mass??1)===0?`static`:`dynamic`);return e.body|(n===`dynamic`?65536:0)})):null,M=j?n.createDataView(n.importBuffer({id:`${this.id}-object-attributes`,byteLength:j.byteLength,usage:e.STORAGE},j),{format:`uint32`,length:this.colliderStorageCount}):void 0,N=Zt(this.count,this.props.iterations??16,this.colliderStorageCount,o,b,s,this.props.maximumMeshTraversalTestsPerPair??65536,Ot(this.props.joints??[],this.props.bodies),!!this.props.joints?.length,this.props.linearDamping??0,this.props.angularDamping??0,this.props.joints?.length??0,this.props.compactContacts??!0,this.props.collisionPartitionSize,this.props.ensembleBodiesPerInstance,this.props.parallelContactSolver===`block`,this.colliders.some(e=>e.shape.type===`height-field`),this.props.ensemblePairsPerInstance),P={parallelReset:[`parallelState`],parallelResetCounters:[`parallelState`],parallelActiveBodies:[`bodies`,`sleepStates`,`parallelState`],parallelPrepareSleep:[`parallelState`],parallelCompact:[`manifolds`,`parallelState`,...this.ensembleBuffer?[`targets`]:[]],parallelDispatchCount:[`parallelState`,`parallelDispatch`],parallelActive:[`bodies`,`sleepStates`,`manifolds`,`parallelState`],parallelActiveCount:[`parallelState`,`parallelDispatch`],parallelLink:[`velocities`,`angularVelocities`,`bodies`,`manifolds`,`parallelState`],parallelUnion:[`bodies`,`manifolds`,`parallelState`],parallelCompress:[`sleepStates`,`parallelState`],parallelWakeRoots:[`bodies`,`sleepStates`,`parallelState`],parallelWakeBodies:[`bodies`,`sleepStates`,`parallelState`],parallelWarm:[`positions`,`orientations`,`velocities`,`bodies`,`manifolds`,`sleepStates`,`parallelState`],parallelPairs:[`settings`,`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`,`manifolds`,`sleepStates`,`parallelState`],parallelGather:[`velocities`,`angularVelocities`,`bodies`,`sleepStates`,`parallelState`],parallelAdvance:[`settings`,`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`,`sleepStates`,`targets`,...this.ensembleBuffer?[]:[`parallelState`]],parallelMarkSleep:[`settings`,`bodies`,`sleepStates`,`parallelState`],parallelSleep:[`velocities`,`angularVelocities`,`bodies`,`sleepStates`,`parallelState`]};if(P.parallelSolve=P.parallelPairs,this.props.joints?.length){let e=[`settings`,`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`,`sleepStates`,`targets`];P.parallelJointWarm=e,P.parallelJointSolve=e,P.parallelSolve=[...new Set([...P.parallelSolve,...e])]}this.simulationStatistics=h(`simulation-statistics`,64);let F=n.importBuffer({id:`${this.id}-statistics`,byteLength:64,usage:e.STORAGE},this.simulationStatistics),ee=new Uint32Array(this.count);for(let e of this.props.continuous?.bodies??[])ee[e]=this.colliders.findIndex(t=>t.body===e)+1;let te=this.props.continuous?Pt(n,this.id,N,this.count,ee,this.props.continuous.maximumImpacts??4,k,h,!!this.props.joints?.length,this.props.continuous.mode===`convex`?this.props.continuous.maximumCandidates??this.maximumPairs:0,this.colliderStorageCount,o,this.colliders.some(e=>e.shape.type===`convex-hull`)):void 0,I=p?Vt(n,this.id,N,this.colliderStorageCount,p,this.props.triggerEventCapacity??256,k,{name:`triggerStatistics`,buffer:this.simulationStatistics,resource:F,location:18},h,!!this.props.joints?.length,o):void 0;this.triggerEvents=I?.events??null,I&&p&&(this.triggerHistory={buffer:I.history,groups:p.groups});let L={integrate:`Apply gravity and advance body velocities and predicted poses for this timestep.`,prepare:`Reset broad-phase counters before generating potential collider pairs.`,bounds:`Compute world-space collider bounds for broad-phase collision detection.`,collide:`Find overlapping collider pairs and generate contact manifolds.`,meshCollide:`Generate contacts against triangle meshes and heightfields.`,meshCollect:`Collect mesh contacts for the parallel constraint solver.`,solve:`Resolve contact and joint constraints, including friction and restitution.`,finish:`Publish solved body poses and update sleeping state.`,parallelReset:`Initialize body ownership for parallel contact islands.`,parallelCompact:`Compact live contact manifolds into a reusable GPU work queue.`,parallelDispatchCount:`Build indirect workgroup counts from the compact contact queue.`,parallelLink:`Link bodies connected by active contacts or joints.`,parallelUnion:`Merge connected bodies into constraint islands.`,parallelCompress:`Compress island links to their root body.`,parallelWakeRoots:`Mark islands that must wake for active constraints.`,parallelWakeBodies:`Wake bodies belonging to active constraint islands.`,parallelActive:`Compact awake bodies and contacts after connected islands wake.`,parallelActiveCount:`Build indirect dispatches for awake solver work.`,parallelAdvance:`Advance body poses using the solved velocities.`,parallelMarkSleep:`Identify islands whose bodies are quiet enough to sleep.`,parallelSleep:`Put quiet constraint islands to sleep.`},R,z;if(this.vehicles.length){let t=new Float32Array(this.getVehicleByteLength()/4);for(let[e,n]of this.vehicles.entries()){let r=t.subarray(e*512/4,(e+1)*512/4);r.set([n.radius,n.travel,n.springRate,n.damping,n.grip,n.motorTorque,n.brakeTorque,n.wheelInertia],4),new Uint32Array(r.buffer,r.byteOffset,r.length).set([n.chassis,n.terrainCollider],12),r.set([n.steeringWheelbase??0,n.antiRollRate??0],14);let[i,a]=n.slipGain??[1.1,1.5];n.wheels.forEach((e,t)=>{let o=16+t*12;r.set([...e.mount,i+1],o),r.set([Number(!!e.steer),Number(!!e.drive),a+1],o+4),r[o+10]=n.travel,r.set([1,0,0,0,0,1,0,0,0,0,1,0,e.mount[0],e.mount[1],e.mount[2]-n.travel,1],64+16*t)})}if(this.multiSurfaceVehicles){let e=new Uint32Array(t.buffer,this.vehicles.length*512);e.fill(4294967295);for(let[t,n]of this.vehicles.entries())e.set(n.additionalTerrainColliders??[],t*4)}this.vehicleBuffer=h(`vehicle`,t),R={buffer:this.vehicleBuffer,resource:n.importBuffer({id:this.id+`-vehicle`,byteLength:t.byteLength,usage:e.STORAGE|e.COPY_SRC},this.vehicleBuffer)};let r=k.find(e=>e.name===`ensemble`),i=[...k.filter(e=>[`settings`,`positions`,`orientations`,`velocities`,`angularVelocities`,`bodies`,`sleepStates`,`ensemble`].includes(e.name)),{name:`vehicle`,location:12,...R}],a={id:this.id+`-suspension`,source:tt(N)+jt+rt(this.vehicles.length,this.multiSurfaceVehicles,this.vehiclesPerInstance),entryPoint:`advanceVehicle`,shaderLayout:{bindings:i.map(({name:e,location:t})=>e===`settings`?{name:e,location:t,group:0,type:`uniform`}:{name:e,location:t,group:0,type:e===`bodies`||e===`ensemble`?`read-only-storage`:`storage`})}},o=e=>({encode:({computePass:t,getBuffer:n})=>{Object.assign(e.bindings,Object.fromEntries(i.map(e=>[e.name,n(e.resource)]))),r?e.kernel.dispatchIndirect(t,{bindings:e.bindings,indirectBuffer:n(r.resource),indirectOffset:16}):e.kernel.dispatch(t,{bindings:e.bindings,x:this.vehicles.length})},destroy:()=>e.kernel.destroy()});z=()=>n.addComputePass({id:a.id,description:`Sweep four wheels and apply suspension and tire forces per chassis.`,resources:[...i.map(e=>({buffer:e.resource,usage:e.name===`settings`?`uniform`:e.name===`bodies`||e.name===`ensemble`?`storage-read`:`storage-read-write`})),...r?[{buffer:r.resource,usage:`indirect`}]:[]],compile:()=>o(K(n.device,a)),compileAsync:async()=>o(await q(n.device,a))})}let B=[`positions`,`orientations`,`velocities`,`angularVelocities`,`sleepStates`,`targets`].map(e=>{let t=k.find(t=>t.name===e);return{buffer:t.buffer,resource:t.resource}}),V=this.props.failurePolicy===`rollback`?this.ensembleBuffer?Ht(n,this.id,B,{buffer:this.simulationStatistics,resource:F},k.find(e=>e.name===`ensemble`),k.find(e=>e.name===`manifolds`),this.props.ensembleBodiesPerInstance,this.maximumPairs,h,R&&{state:R,vehiclesPerInstance:this.vehiclesPerInstance},this.props.ensemblePairsPerInstance):Ut(n,this.id,[...B,k.find(e=>e.name===`manifolds`),...R?[R]:[]],{buffer:this.simulationStatistics,resource:F},h):void 0;for(let i of[...this.ensembleBuffer?[`ensembleClear`,`ensembleMark`,`ensembleCompact`,`ensembleDispatch`]:[],`integrate`,...a?[...this.ensembleBuffer?[`prepareStart`]:[],`prepare`,`bounds`]:[],`collide`,...o?[`meshCollide`]:[],...s?[...o?[`meshCollect`]:[],...this.ensembleBuffer&&this.props.compactContacts!==!1?[`parallelResetCounters`]:[],`parallelReset`,...this.props.compactContacts===!1?[]:[`parallelCompact`,`parallelDispatchCount`],`parallelLink`,`parallelUnion`,`parallelCompress`,`parallelWakeRoots`,`parallelWakeBodies`,...this.props.compactContacts===!1?[]:[...this.ensembleBuffer?[`parallelActiveBodies`]:[],`parallelActive`,`parallelActiveCount`],`parallelSolve`,`parallelAdvance`,...this.ensembleBuffer?[`parallelPrepareSleep`]:[],`parallelMarkSleep`,`parallelSleep`]:[...o&&this.props.joints?.length?[`meshCollect`]:[],`solve`,`finish`]]){if(i===`integrate`&&(V?.save?.(),z?.()),a&&i===`collide`){let r=k.find(e=>e.name===`bodies`),i=k.find(e=>e.name===`minima`),a=k.find(e=>e.name===`maxima`),o=this.ensembleBuffer?h(`ensemble-buckets`,(2**Math.ceil(Math.log2(Math.max(1,this.colliderStorageCount*2)))+this.colliderStorageCount+2)*4):void 0,s=new mt({...o?{bucketState:n.createDataView(n.importBuffer({id:o.id,byteLength:o.byteLength,usage:e.STORAGE},o),{format:`uint32`,length:o.byteLength/4})}:{},id:`${this.id}-broad-phase`,objectMetadata:M,partitionSize:this.props.collisionPartitionSize,...this.ensembleBuffer?{activeInstances:n.createDataView(k.find(e=>e.name===`ensemble`).resource,{format:`uint32`,length:this.ensembleBuffer.byteLength/4})}:{},maximumCandidateTestsPerQuery:this.props.maximumCandidateTestsPerCollider,minima:n.createDataView(i.resource,{format:`float32x3`,length:this.colliderStorageCount}),maxima:n.createDataView(a.resource,{format:`float32x3`,length:this.colliderStorageCount}),pairs:n.createDataView(r.resource,{format:`uint32x2`,length:this.maximumPairs,byteOffset:l*4}),diagnostics:n.createDataView(r.resource,{format:`uint32`,length:8,byteOffset:u*4})});t(n,s.getCommandNodes(n))}let c=[...i.startsWith(`parallel`)?k.filter(e=>!P[i].includes(e.name)).map(e=>e.name):i===`meshCollect`?[`sleepStates`,...this.ensembleBuffer?[]:[`targets`],`parallelState`]:[`prepare`,`prepareStart`].includes(i)?k.filter(e=>!(i===`prepareStart`?[`targets`]:[`targets`,`manifolds`]).includes(e.name)).map(e=>e.name):i===`bounds`?k.filter(e=>![`settings`,`positions`,`orientations`,`bodies`,`minima`,`maxima`].includes(e.name)).map(e=>e.name):i===`meshCollide`?[`velocities`,`angularVelocities`,`manifolds`,`sleepStates`,`targets`]:i===`integrate`?[`manifolds`,...this.ensembleBuffer?[`meshTasks`]:[]]:i===`collide`?[`sleepStates`,...o||a||this.props.joints?.length?[]:[`targets`]]:i===`finish`?[`manifolds`,`meshTasks`]:this.props.joints?.length?[]:[`targets`],...i===`solve`&&this.props.joints?.length?[`meshTasks`]:[],...i.startsWith(`parallel`)?[]:[`parallelState`,`parallelDispatch`],...i===`bounds`?[]:[`minima`,`maxima`]],d=[`integrate`,`bounds`,`prepare`,`parallelReset`,`parallelPrepareSleep`,`parallelActiveBodies`,`parallelCompact`,`parallelActive`,`parallelLink`,`parallelUnion`,`parallelCompress`,`parallelWakeRoots`,`parallelWakeBodies`,`parallelAdvance`,`parallelMarkSleep`,`parallelSleep`].includes(i),f=e=>i.startsWith(`ensemble`)?e===`ensemble`||i===`ensembleClear`&&o&&[`meshTasks`,`targets`].includes(e):e===`ensemble`?d:!c.includes(e),p=k.filter(e=>f(e.name)),m={attributes:[],bindings:A.bindings.filter(e=>f(e.name)).map(e=>e.name===`ensemble`&&!i.startsWith(`ensemble`)?{...e,type:`read-only-storage`}:e)},g=s&&this.props.compactContacts!==!1&&[`parallelSolve`,`parallelLink`,`parallelUnion`,...this.ensembleBuffer?[`parallelActive`]:[]].includes(i),_=k.find(e=>e.name===`parallelDispatch`),v=k.find(e=>e.name===`ensemble`),y=!!(this.ensembleBuffer&&[`integrate`,`bounds`,`parallelAdvance`,`parallelCompress`,`parallelWakeRoots`,`parallelWakeBodies`,`parallelPrepareSleep`,`parallelMarkSleep`,`parallelSleep`,`parallelActiveBodies`,...this.props.compactContacts===!1?[]:[`parallelReset`]].includes(i)),b=y?[{buffer:v.resource,usage:`indirect`}]:g?[{buffer:_.resource,usage:`indirect`}]:[];if(i===`parallelSolve`){let e=[`parallelWarm`,`parallelPairs`,`parallelGather`,...this.props.joints?.length?[`parallelJointWarm`,`parallelJointSolve`]:[]],t=e.map(e=>({id:`${this.id}-${e}`,source:N,entryPoint:e,shaderLayout:{attributes:[],bindings:m.bindings.filter(t=>P[e].includes(t.name))}})),r=t=>({encode:({computePass:n,getBuffer:r})=>{let i={};for(let e of p)i[e.name]=r(e.resource);for(let[n,r]of t.entries())Object.assign(r.bindings,Object.fromEntries(Object.entries(i).filter(([t])=>P[e[n]].includes(t))));let a=e=>{g?e.kernel.dispatchIndirect(n,{bindings:e.bindings,indirectBuffer:r(_.resource),indirectOffset:16}):e.kernel.dispatch(n,{bindings:e.bindings,x:Math.ceil(this.maximumPairs/64)})},o=e=>{g?e.kernel.dispatchIndirect(n,{bindings:e.bindings,indirectBuffer:r(_.resource),indirectOffset:32}):e.kernel.dispatch(n,{bindings:e.bindings,x:Math.ceil(this.count/64)})};a(t[0]),o(t[2]),t[3]&&t[3].kernel.dispatch(n,{bindings:t[3].bindings,x:1});for(let e=0;e<(this.props.iterations??16);e++)a(t[1]),o(t[2]),t[4]&&t[4].kernel.dispatch(n,{bindings:t[4].bindings,x:1})},destroy:()=>{for(let e of t)e.kernel.destroy()}});n.addComputePass({id:`${this.id}-solve`,workload:{commandCount:(this.props.joints?.length?3:2)+(this.props.joints?.length?3:2)*(this.props.iterations??16)},description:L.solve,resources:[...b,...p.map(e=>({buffer:e.resource,usage:e.name===`settings`?`uniform`:e.name===`bodies`?`storage-read`:`storage-read-write`}))],compile:({device:e})=>r(t.map(t=>K(e,t))),compileAsync:async({device:e})=>r(await Promise.all(t.map(t=>q(e,t))))});continue}let x=e=>({encode:({computePass:t,getBuffer:n})=>{let r={};for(let e of p)r[e.name]=n(e.resource);if(Object.assign(e.bindings,r),y)e.kernel.dispatchIndirect(t,{bindings:e.bindings,indirectBuffer:n(v.resource),indirectOffset:i===`bounds`?32:16});else if(g)e.kernel.dispatchIndirect(t,{bindings:e.bindings,indirectBuffer:n(_.resource),indirectOffset:0});else if(i===`meshCollide`){let r=k.find(e=>e.name===`targets`);e.kernel.dispatchIndirect(t,{bindings:e.bindings,indirectBuffer:n(r.resource),indirectOffset:this.count*32})}else e.kernel.dispatch(t,{bindings:e.bindings,x:i===`ensembleDispatch`?1:i.startsWith(`ensemble`)||this.ensembleBuffer&&[`prepare`,`parallelCompact`].includes(i)?Math.ceil(this.count/this.props.ensembleBodiesPerInstance/64):[`parallelLink`,`parallelUnion`,`parallelCompact`].includes(i)?Math.ceil(this.maximumPairs/64):i===`parallelActive`?Math.ceil(Math.max(this.maximumPairs,this.count)/64):[`parallelDispatchCount`,`parallelActiveCount`,`parallelResetCounters`].includes(i)?1:i.startsWith(`parallel`)?Math.ceil(this.count/64):i===`collide`?Math.ceil(this.maximumPairs/64):i===`bounds`?Math.ceil(this.colliderStorageCount/64):i===`integrate`?Math.ceil(this.count/64):1})},destroy:()=>e.kernel.destroy()}),S={id:`${this.id}-${i}`,source:i.startsWith(`ensemble`)?N:tt(N),entryPoint:i,shaderLayout:m};n.addComputePass({id:S.id,workload:{commandCount:1},description:L[i],resources:[...b,...p.map(e=>({buffer:e.resource,usage:e.location===0?`uniform`:e.name===`bodies`||e.name===`ensemble`&&!i.startsWith(`ensemble`)?`storage-read`:`storage-read-write`})),...i===`meshCollide`?[{buffer:k.find(e=>e.name===`targets`).resource,usage:`indirect`}]:[]],compile:({device:e})=>x(K(e,S)),compileAsync:async({device:e})=>x(await q(e,S))}),i===`integrate`&&r&&Qe(n,this.id,r,r.colliders?an(this.colliders,this.props.bodies).indices:new Uint32Array(this.count),k)}te?.finish(),I?.sample(),V?.validate();let H=e=>{let t=k.find(t=>t.name===e);return{buffer:t.buffer,resource:t.resource}};if(_t(n,`${this.id}-diagnostics`,this.simulationStatistics,{statisticsResource:F,...V?{validity:V.validity}:{},...I?{triggers:I.samples}:{},...te?{continuous:{...te.status,count:this.count}}:{},...a?{broadPhase:{...H(`bodies`),wordOffset:u},targets:{...H(`targets`),wordOffset:this.count*8+4}}:{},...o?{meshTasks:H(`meshTasks`)}:{},...s?{parallelState:H(`parallelState`)}:{}}),V?.restore(),this.ensembleBuffer&&nt(n,this.id,this.count/this.props.ensembleBodiesPerInstance,this.props.ensembleBodiesPerInstance,H(`bodies`),H(`sleepStates`),H(`ensemble`),{buffer:this.simulationStatistics,resource:F},this.props.ensemblePairsPerInstance?{...H(`targets`),wordOffset:wt(this.count,this.count/this.props.ensembleBodiesPerInstance,this.maximumPairs,!0).failureOffset}:void 0),I?.publish(),this.props.publicationBounds||this.props.publishPoses){let e=Wt(n,this.id,this.props.bodies,this.props.publicationBounds??this.props.bodies.map(()=>[[0,0,0],[0,0,0]]),H(`positions`),H(`orientations`),h);this.encodePosePublication=e.encode,this.poseMatrices=e.matrices,this.poseBounds=this.props.publicationBounds?e.bounds:null}if(this.props.eventCapacity){let t=h(`contact-history`,this.maximumPairs*16);this.contactHistory=t,this.contactEvents=h(`contact-events`,16+this.props.eventCapacity*64);let r=[...k.filter(e=>[`bodies`,`manifolds`,`ensemble`].includes(e.name)),...this.props.failurePolicy===`rollback`?[{name:`eventStatistics`,buffer:this.simulationStatistics,resource:F,location:14}]:[],...[{name:`contactHistory`,buffer:t,location:12},{name:`contactEvents`,buffer:this.contactEvents,location:13}].map(t=>({...t,resource:n.importBuffer({id:`${this.id}-${t.name}`,byteLength:t.buffer.byteLength,usage:e.STORAGE},t.buffer)}))].map(({name:e,resource:t,location:n})=>({name:e,resource:t,location:n,readOnly:e===`bodies`||e===`eventStatistics`}));Lt(n,{id:`${this.id}-contact-events`,rowCount:this.maximumPairs,capacity:this.props.eventCapacity,ring:`contactEvents`,source:N+$t(this.props.eventCapacity,this.props.impactImpulseThreshold??1,this.props.failurePolicy===`rollback`,this.props.ensemblePairsPerInstance),classify:r.filter(e=>![`bodies`,`contactEvents`].includes(e.name)),commit:r.filter(e=>[`eventStatistics`,`contactEvents`].includes(e.name)),publish:r.filter(e=>![`eventStatistics`,`ensemble`].includes(e.name))})}if(this.props.enableQueries){this.querySettings=h(`query-settings`,48,!0),this.querySelection=h(`query-selection`,Math.max(4,this.colliderStorageCount*4)),this.queryOutput=h(`query-output`,16+Math.max(1,this.colliderStorageCount)*48);let e={id:`${this.id}-queries`,source:N+jt+xt,entryPoint:`queryColliders`,shaderLayout:{bindings:[...A.bindings.filter(e=>[`positions`,`orientations`,`bodies`].includes(e.name)),{name:`query`,group:0,location:12,type:`uniform`},{name:`querySelection`,group:0,location:13,type:`read-only-storage`},{name:`queryOutput`,group:0,location:14,type:`storage`}]},bindings:{positions:this.positions,orientations:this.orientations,bodies:T,query:this.querySettings,querySelection:this.querySelection,queryOutput:this.queryOutput}};if(this.queryComputation=K(n.device,e),this.queryReduction=K(n.device,{...e,entryPoint:`reduceQueries`,shaderLayout:{bindings:e.shaderLayout.bindings.filter(e=>[`query`,`querySelection`,`queryOutput`].includes(e.name))},bindings:{query:this.querySettings,querySelection:this.querySelection,queryOutput:this.queryOutput}}),this.props.queryBatchCapacity){let t=this.props.queryBatchCapacity;this.batchCastCommands=h(`query-batch-commands`,t*48),this.batchCastResults=h(`query-batch-results`,t*64);let r={positions:this.positions,orientations:this.orientations,bodies:T,querySelection:this.querySelection,batchCommands:this.batchCastCommands,batchResults:this.batchCastResults},i=[...e.shaderLayout.bindings.filter(e=>[`positions`,`orientations`,`bodies`,`querySelection`].includes(e.name)),{name:`batchCommands`,group:0,location:30,type:`read-only-storage`},{name:`batchResults`,group:0,location:31,type:`storage`}];this.batchCast=K(n.device,{id:`${this.id}-batched-casts`,entryPoint:`castBatch`,source:e.source+St(),shaderLayout:{bindings:i},bindings:r}),this.props.queryBatchIndex&&this.colliderCount&&(this.batchCastOrder=an(this.colliders,this.props.bodies),this.batchCastOrder.indexedCount&&(this.batchCastIndex=sn(n.device,{id:`${this.id}-cast-index`,source:e.source,layout:i,buffers:r,indexedCount:this.batchCastOrder.indexedCount})))}}this.controlSettings=h(`control-settings`,64,!0);let U={id:`${this.id}-impulse`,source:N+`
struct Command { impulse: vec4f, point: vec4f, orientation: vec4f, bodyIndex: vec4u }
@group(0) @binding(8) var<uniform> command: Command;
@compute @workgroup_size(1) fn control() {
 if(command.bodyIndex.y==0u) {applyImpulse(command.bodyIndex.x,command.point.xyz,command.impulse.xyz);}
 else if(command.bodyIndex.y==6u){
  let body=command.bodyIndex.x;let shift=rotate(orientations[body],command.impulse.xyz);
  positions[body]=vec4f(positions[body].xyz+shift,positions[body].w);
  var linear=velocities[body].xyz+cross(angularVelocities[body].xyz,shift);
  var angular=angularVelocities[body].xyz;
  if(command.point.w>0.0){linear=command.point.xyz;}
  if(command.orientation.w>0.0){angular=command.orientation.xyz;}
  if(bodies.bodies[body].motion.x==0.0){linear=vec3f(0);angular=vec3f(0);}
  velocities[body]=vec4f(linear,command.impulse.w);angularVelocities[body]=vec4f(angular,0);
  if(command.bodyIndex.z!=0u){targets.entries[body].position.w=0.0;}
 }
 else if(command.bodyIndex.y==5u){let body=command.bodyIndex.x;if(dynamic(body)){angularVelocities[body]=vec4f(angularVelocities[body].xyz+inverseInertia(body,command.impulse.xyz),0);}}
 else if(command.bodyIndex.y==2u) {applyImpulse(command.bodyIndex.x,positions[command.bodyIndex.x].xyz,command.impulse.xyz);}
 ${this.props.joints?.length?`else if(command.bodyIndex.y==3u){targets.joints[command.bodyIndex.x].control.x=command.impulse.x;}`:``}
 else {targets.entries[command.bodyIndex.x].position=vec4f(command.point.xyz,1);targets.entries[command.bodyIndex.x].orientation=command.orientation;}
}
@compute @workgroup_size(64) fn invalidate(@builtin(global_invocation_id) invocation:vec3u) {
 let index=invocation.x+invocation.y*4194240u;
 if(index<BODY_COUNT){sleepStates[index]=vec4f(0);}
 if(index<PAIR_CAPACITY){manifolds[index].count=0u;}
 ${this.props.joints?.length?`if(index<${this.props.joints.length}u){for(var row=0u;row<8u;row++){targets.joints[index].impulses[row]=0.0;}}`:``}
}`,entryPoint:`control`,shaderLayout:{bindings:[...A.bindings.filter(e=>![`settings`,`meshTasks`,`parallelState`,`parallelDispatch`,`minima`,`maxima`].includes(e.name)),{name:`command`,group:0,location:8,type:`uniform`}]},bindings:{...Object.fromEntries(Object.entries(D).filter(([e])=>![`settings`,`meshTasks`,`parallelState`,`parallelDispatch`,`minima`,`maxima`].includes(e))),command:this.controlSettings}};this.control=K(n.device,{...U,shaderLayout:{bindings:U.shaderLayout.bindings.filter(e=>![`sleepStates`,`manifolds`].includes(e.name))},bindings:Object.fromEntries(Object.entries(U.bindings).filter(([e])=>![`sleepStates`,`manifolds`].includes(e)))});let ne=[`sleepStates`,`manifolds`,...this.props.joints?.length?[`targets`]:[]];this.invalidation=K(n.device,{...U,id:`${this.id}-invalidate`,entryPoint:`invalidate`,shaderLayout:{bindings:U.shaderLayout.bindings.filter(e=>ne.includes(e.name))},bindings:Object.fromEntries(Object.entries(U.bindings).filter(([e])=>ne.includes(e)))}),this.heightFieldSlots.size&&!this.ensembleBuffer&&(this.terrainWake=K(n.device,{id:`${this.id}-terrain-wake`,entryPoint:`wakeTerrain`,source:U.source+`
@group(0) @binding(26) var<storage,read_write> terrainSleep:array<atomic<u32>>;
@compute @workgroup_size(64) fn wakeTerrain(@builtin(global_invocation_id) invocation:vec3u) {
 let collider=invocation.x;if(collider>=COLLIDER_COUNT){return;}
 let body=colliderBody(collider);if(!dynamic(body)){return;}
 let tile=command.bodyIndex.x;if(bodies.colliders[tile].padding.w==0.0){return;}
 if(any(abs(colliderPosition(collider)-colliderPosition(tile))>shapeWorldExtent(collider)+shapeWorldExtent(tile)+vec3f(settings.solver.x))){return;}
 // Several colliders on one sleeping body may all overlap the tile.
 for(var axis=0u;axis<4u;axis++){atomicStore(&terrainSleep[body*4u+axis],0u);}
}`,shaderLayout:{bindings:[...A.bindings.filter(e=>[`settings`,`positions`,`orientations`,`bodies`].includes(e.name)),{name:`command`,group:0,location:8,type:`uniform`},{name:`terrainSleep`,group:0,location:26,type:`storage`}]},bindings:{settings:D.settings,positions:D.positions,orientations:D.orientations,bodies:D.bodies,command:this.controlSettings,terrainSleep:this.sleepStates}}))}wakeTerrainFootprint(e){let{kernel:t,bindings:n}=this.terrainWake;this.controlSettings.write(new Uint32Array([e]),48);let r=this.device.createCommandEncoder(),i=r.beginComputePass();t.dispatch(i,{bindings:n,x:Math.ceil(this.colliderStorageCount/64)}),i.end(),this.device.submit(r.finish())}invalidateState(e){this.ensembleBuffer?.write(new Uint32Array([1]),4);let t=Math.ceil(Math.max(this.count,this.maximumPairs,this.props.joints?.length??0)/64);this.invalidation.kernel.dispatch(e,{bindings:this.invalidation.bindings,x:Math.min(65535,t),y:Math.ceil(t/65535)})}get origin(){return[...this.worldOrigin]}shiftOrigin(e){if(!this.device||this.destroyed||this.queryPending||this.eventReadsPending)throw Error(`Origin shifting requires an idle attached world`);if(e.length!==3||e.some(e=>!Number.isFinite(e)||Math.fround(e)!==e))throw Error(`Origin shift must be an exactly representable float32 vector`);e.every(e=>e===0)||($e(this.device,this.id,this.ownedBuffers,this.count,this.colliderStorageCount,this.maximumPairs,this.props.eventCapacity??0,e),this.worldOrigin=this.worldOrigin.map((t,n)=>t+e[n]),this.publishPoses())}getBodyMode(e){let t=this.props.bodies[e];return t?t.mode??((t.mass??1)===0?`static`:`dynamic`):void 0}setVehicleControls(e,t,n,r=0){if(!this.vehicleBuffer||this.destroyed||!this.vehicles[r]||![e,t,n].every(e=>Number.isFinite(Math.fround(e))))throw Error(`Invalid vehicle controls`);if(this.vehicleBuffer.write(new Float32Array([Math.max(-1,Math.min(1,e)),t,Math.max(0,Math.min(1,n)),0]),r*512),this.vehiclesPerInstance){let e=Math.floor(r/this.vehiclesPerInstance);this.ensembleBuffer.write(new Uint32Array([1]),(16+e*8+6)*4)}}get vehicleWheelPoses(){return this.getVehicleWheelPoses()}getVehicleWheelPoses(e=0){return this.vehicleBuffer&&!this.destroyed&&this.vehicles[e]?{buffer:this.vehicleBuffer,byteOffset:e*512+256,byteLength:256}:null}copyVehicleMotionFrom(e,t=0,n=0){let r=e.vehicleBuffer,i=this.vehicleBuffer,a=e.vehicles[n];if(!this.device||!r||!i||!a)return;let o=this.device.createCommandEncoder();this.vehicles[t]?.wheels.forEach((e,s)=>{let c=a.wheels.findIndex(t=>t.mount.every((t,n)=>t===e.mount[n]));c<0||(o.copyBufferToBuffer({sourceBuffer:r,destinationBuffer:i,sourceOffset:n*512+92+c*48,destinationOffset:t*512+92+s*48,size:20}),o.copyBufferToBuffer({sourceBuffer:r,destinationBuffer:i,sourceOffset:n*512+256+c*64,destinationOffset:t*512+256+s*64,size:64}))}),this.device.submit(o.finish())}async readVehicleWheels(e=0){if(!this.vehicleBuffer||this.destroyed||!this.vehicles[e])throw Error(`Vehicle unavailable`);let t=await this.vehicleBuffer.readAsync(e*512,256),n=new Float32Array(t.buffer,t.byteOffset,t.byteLength/4);return Array.from({length:4},(e,t)=>{let r=24+t*12;return{speed:n[r],angle:n[r+1],length:n[r+2],load:n[r+3],steering:n[r-1]}})}applyImpulse(e,t,n){if(!this.control||!this.device||!this.controlSettings||this.destroyed||!Number.isInteger(e)||e<0||e>=this.count||![...t,...n??[]].every(Number.isFinite))throw Error(`Invalid rigid-body impulse`);let r=new ArrayBuffer(64);new Float32Array(r).set([...t,0,...n??[0,0,0],0]),new Uint32Array(r)[12]=e,new Uint32Array(r)[13]=n?0:2,this.controlSettings.write(new Uint8Array(r));let i=this.device.createCommandEncoder(),a=i.beginComputePass();this.control.kernel.dispatch(a,{bindings:this.control.bindings,x:1}),this.invalidateState(a),a.end(),this.device.submit(i.finish())}getBodyParameters(e,{deriveInertia:t=!0}={}){let n=this.props.bodies[e];if(!n||this.destroyed)throw Error(`Invalid body`);let{mode:r,mass:i,centerOfMass:a,inertiaDiagonal:o,inertiaOrientation:s,velocity:c,angularVelocity:l,gravityFactor:u}=n,d=ft(i??1,this.colliders.filter(t=>t.body===e),a??[0,0,0]);return structuredClone({mode:r??((i??1)===0?`static`:`dynamic`),mass:i??1,centerOfMass:a??[0,0,0],inertiaDiagonal:o??(t?d.diagonal:void 0),inertiaOrientation:s??(t?o?[0,0,0,1]:d.orientation:void 0),velocity:c??[0,0,0],angularVelocity:l??[0,0,0],gravityFactor:u??1})}publishPoses(){if(!this.device||this.destroyed)throw Error(`Unavailable physics world`);if(!this.encodePosePublication)return;let e=this.device.createCommandEncoder();this.encodePosePublication(e),this.device.submit(e.finish())}setPublicationBounds(e){if(!this.poseBounds||e.length!==this.count||e.some(e=>e.length!==2||e.some(e=>e.length!==3||!e.every(e=>Number.isFinite(Math.fround(e))))||e[0].some((t,n)=>t>e[1][n])))throw Error(`Invalid publication bounds`);let t=this.ownedBuffers.find(e=>e.id===`${this.id}-pose-metadata`),n=new Float32Array(this.count*12);for(let[t,r]of this.props.bodies.entries())n.set([...r.centerOfMass??[0,0,0],0,...e[t][0],0,...e[t][1],0],t*12);t.write(n),this.props.publicationBounds=structuredClone(e)}getColliderTransform(e){let t=this.colliders[e];if(!Number.isInteger(e)||!t||this.destroyed)throw Error(`Invalid collider`);return{position:[...t.position??[0,0,0]],orientation:X(t.orientation)}}getColliderShapeScale(e){return this.getColliderShape(e),[...this.colliderShapeScales.get(e)??[1,1,1]]}getColliderShape(e){let t=this.colliders[e];if(!Number.isInteger(e)||!t||this.destroyed)throw Error(`Invalid collider`);return structuredClone(t.shape)}setColliderShapes(e){if(!this.device||this.destroyed)throw Error(`World is not attached`);let t=new Set,n=e.map(e=>{let n=this.getColliderShape(e.collider),r=structuredClone(e.shape);if(e.shapeScale&&(e.shapeScale.length!==3||e.shapeScale.some(e=>!Number.isFinite(e)||e<=0)))throw Error(`Invalid collider shape scale`);if(t.has(e.collider)||n.type!==r.type||r.type===`convex-hull`||r.type===`triangle-mesh`||r.type===`height-field`)throw Error(`Shape edit requires a topology rebuild`);t.add(e.collider);let i=Xe(r),a=dt([{shape:r}]).shapes[0];if(![...a.dimensions,i.volume,...i.tensor,...i.center].every(e=>Number.isFinite(Math.fround(e))))throw Error(`Shape exceeds float32 range`);return{collider:e.collider,shape:r,dimensions:a.dimensions,shapeScale:e.shapeScale}}),r=this.ownedBuffers.find(e=>e.id===`${this.id}-bodies`);if(!r)throw Error(`World is not attached`);for(let e of n)r.write(new Float32Array(e.dimensions),this.count*48+e.collider*96),this.colliders[e.collider].shape=e.shape,e.shapeScale&&this.colliderShapeScales.set(e.collider,[...e.shapeScale]);for(let e of new Set(n.map(e=>this.colliders[e.collider].body)))this.updateColliderDefinitions(e),this.setBodyParameters(e,{})}setHeightFieldTiles(e){if(!e.length)return;let t=this.ownedBuffers.find(e=>e.id===`${this.id}-bodies`);if(!t||this.destroyed||this.queryPending||this.eventReadsPending)throw Error(`Terrain streaming requires an idle attached world`);let n=new Set,r=this.terrainAtlas?new Map:void 0,i=e.map(({collider:e,field:t,position:i})=>{let a=this.colliders[e],o=this.heightFieldSlots.get(e);if(o===void 0&&!(this.terrainAtlas&&this.ensembleTerrainSlots.has(e))||a?.shape.type!==`height-field`||n.has(e))throw Error(`Invalid writable height-field slot`);n.add(e);let s=a.shape.field;if(t&&(t.width!==s.width||t.height!==s.height))throw Error(`Height-field slot dimensions are fixed`);let c=this.props.bodies[a.body].centerOfMass??[0,0,0],l=i?.map((e,t)=>e-c[t]);if(i&&(i.length!==3||!l?.every(e=>Number.isFinite(Math.fround(e)))))throw Error(`Invalid height-field tile position`);let u=t?r?.get(t):void 0;if(!u){let e=t?structuredClone(t):{...s,heights:void 0,validity:void 0},n=He(e);u={field:e,packed:n,data:r&&n.nodeCount?new Float32Array(n.data):null},t&&r?.set(t,u)}return{collider:a,colliderIndex:e,offset:o,position:i,localOffset:l,...u}}),a=this.terrainAtlas?.bind(i.map(({colliderIndex:e,data:t})=>({collider:e,data:t})));this.terrainRevision===16777215&&(this.wake(),this.terrainRevision=1);let o=++this.terrainRevision;for(let{word:e,data:n}of a?.uploads??[])t.write(n,(this.terrainAtlasWord+e)*4);let s=new Set,c=new Set;for(let e of i){let{collider:n,colliderIndex:r,offset:i,field:l,position:u,localOffset:d,packed:f}=e,p=this.count*48+r*96;if(this.terrainWake&&this.wakeTerrainFootprint(r),a){let e=a.wordsByCollider.get(r),n=e===void 0?0:(this.terrainAtlasWord-this.terrainGeometryWord+e)/4;t.write(new Float32Array([e===void 0?0:n+f.nodeOffset,f.nodeCount,n]),p+72)}else t.write(new Float32Array(f.data),i),t.write(new Float32Array([f.nodeCount]),p+76);t.write(new Float32Array(f.extent),p),t.write(new Float32Array([o,f.triangleCount]),p+88),u&&d&&(t.write(new Float32Array(d),p+16),n.position=[...u]),n.shape={type:`height-field`,field:l},s.add(n.body),this.terrainWake&&this.wakeTerrainFootprint(r),this.props.ensembleBodiesPerInstance&&c.add(Math.floor(n.body/this.props.ensembleBodiesPerInstance))}for(let e of s)this.updateColliderDefinitions(e);for(let e of c)this.wakeEnsembleInstance(e)}getTerrainAtlasStats(){return this.terrainAtlas?.getStats()}setColliderMaterial(e,t){let n=this.colliders[e];if(!this.device||this.destroyed||!Number.isInteger(e)||!n)throw Error(`Invalid collider`);let r=[`average`,`minimum`,`maximum`,`multiply`];if([t.staticFriction??.6,t.dynamicFriction??.6,t.restitution??.1].some(e=>!Number.isFinite(Math.fround(e))||e<0)||(t.restitution??.1)>1||[t.frictionCombine,t.restitutionCombine].some(e=>e!==void 0&&!r.includes(e)))throw Error(`Invalid collider material`);let i=this.props.bodies[n.body],a=this.ownedBuffers.find(e=>e.id===`${this.id}-bodies`);if(!a)throw Error(`World is not attached`);a.write(new Float32Array([t.restitution??i.restitution??.1,t.staticFriction??i.friction??.6,t.dynamicFriction??i.friction??.6]),this.count*48+e*96+48),a.write(new Float32Array([t.restitutionCombine?r.indexOf(t.restitutionCombine):4,t.frictionCombine?r.indexOf(t.frictionCombine):4]),this.count*48+e*96+64),n.material=structuredClone(t),this.updateColliderDefinitions(n.body),this.wake()}setColliderTransform(e,t,n){let r=this.colliders[e];if(this.destroyed||!this.device||!r||!t.every(e=>Number.isFinite(Math.fround(e))))throw Error(`Invalid collider transform`);let i=X(n),a=this.props.bodies[r.body].centerOfMass??[0,0,0];if(this.props.continuous?.mode!==`convex`&&this.props.continuous?.bodies.includes(r.body)&&t.some((e,t)=>e!==a[t]))throw Error(`Collider transform exceeds continuous envelope`);let o=this.ownedBuffers.find(e=>e.id===`${this.id}-bodies`);if(!o)throw Error(`World is not attached`);o.write(new Float32Array([...t.map((e,t)=>e-a[t]),r.body,...i]),this.count*48+e*96+16),r.position=[...t],r.orientation=i,this.updateColliderDefinitions(r.body),this.setBodyParameters(r.body,{})}updateColliderDefinitions(e){let{shape:t,colliders:n,...r}=this.props.bodies[e],i=this.colliders.slice(this.bodyColliderStarts[e],this.bodyColliderStarts[e+1]).map(({body:e,...t})=>t);this.props.bodies[e]={...r,colliders:i}}getColliderMaterial(e){let t=this.colliders[e];if(!t||this.destroyed)throw Error(`Invalid collider`);return structuredClone(t.material??{})}restoreColliderDefinitions(e=0,t=this.count){for(let n=e;n<t;n++){let e=this.props.bodies[n],t=e.colliders??(e.shape?[{shape:e.shape}]:[]);for(let[e,r]of t.entries()){let t=this.colliders[this.bodyColliderStarts[n]+e];t.shape=r.shape,t.material=r.material,t.position=r.position,t.orientation=r.orientation}}}setBodyParameters(e,t){if(!this.device||!this.control||!this.controlSettings||this.destroyed||!Number.isInteger(e)||!this.props.bodies[e])throw Error(`Invalid body mutation`);let n=this.props.bodies[e],r={...n,...structuredClone(t)},i=r.mass??1,a=r.mode??(i===0?`static`:`dynamic`),o=r.centerOfMass??[0,0,0],s=n.centerOfMass??[0,0,0];if(![`static`,`dynamic`,`kinematic`].includes(a)||!Number.isFinite(Math.fround(i))||i<0||![...o,...r.velocity??[],...r.angularVelocity??[],r.gravityFactor??1].every(e=>Number.isFinite(Math.fround(e)))||(r.inertiaDiagonal??[]).some(e=>!Number.isFinite(Math.fround(e))||e<0)||r.inertiaOrientation&&!r.inertiaDiagonal)throw Error(`Invalid motion properties`);if(this.props.joints?.length){let t=[...this.props.bodies];t[e]=r,Dt(this.props.joints,t,this.solver)}let c=this.colliders.filter(t=>t.body===e);for(let e of c){if(e.shape.type===`height-field`&&a!==`static`)throw Error(`Height fields require static bodies`);if((e.shape.type===`convex-hull`||e.shape.type===`triangle-mesh`)&&a!==`static`&&i>0&&(!e.shape.geometry.closed||!(Xe(e.shape).volume>0)))throw Error(`Dynamic meshes require closed positive-volume geometry`)}if(this.props.continuous?.bodies.includes(e)&&(a!==`dynamic`||i===0||this.props.continuous.mode!==`convex`&&(c[0].position??[0,0,0]).some((e,t)=>e!==o[t])))throw Error(`Mutation exceeds the continuous body envelope`);let l=ft(i,c,o),u=r.inertiaDiagonal??l.diagonal,d=X(r.inertiaOrientation??(r.inertiaDiagonal?void 0:l.orientation)),f=this.ownedBuffers.find(e=>e.id===`${this.id}-bodies`);f.write(new Float32Array([...u.map(e=>a===`dynamic`&&e?1/e:0),o[0],...d,a===`static`?0:a===`dynamic`?1:2,r.gravityFactor??1,o[1],o[2]]),e*48);let p=this.ownedBuffers.find(e=>e.id===`${this.id}-object-attributes`);for(let[t,n]of this.colliders.entries())n.body===e&&(f.write(new Float32Array((n.position??[0,0,0]).map((e,t)=>e-o[t])),this.count*48+t*96+16),p?.write(new Uint32Array([e|(a===`dynamic`?65536:0)]),t*4));this.ownedBuffers.find(e=>e.id===`${this.id}-pose-metadata`)?.write(new Float32Array(o),e*48);let m=new ArrayBuffer(64);new Float32Array(m).set([...o.map((e,t)=>e-s[t]),a===`dynamic`&&i?1/i:0,...t.velocity??[0,0,0],+!!t.velocity,...t.angularVelocity??[0,0,0],+!!t.angularVelocity]),new Uint32Array(m).set([e,6,a===this.getBodyMode(e)?0:1],12),this.controlSettings.write(new Uint8Array(m));let h=this.device.createCommandEncoder(),g=h.beginComputePass();this.control.kernel.dispatch(g,{bindings:this.control.bindings,x:1}),this.invalidateState(g),g.end(),this.device.submit(h.finish());let _=[...this.props.bodies];_[e]=r,this.props.bodies=_}applyAngularImpulse(e,t){if(!this.control||!this.device||!this.controlSettings||this.destroyed||!Number.isInteger(e)||e<0||e>=this.count||!t.every(Number.isFinite))throw Error(`Invalid angular impulse`);let n=new ArrayBuffer(64);new Float32Array(n).set(t),new Uint32Array(n)[12]=e,new Uint32Array(n)[13]=5,this.controlSettings.write(new Uint8Array(n));let r=this.device.createCommandEncoder(),i=r.beginComputePass();this.control.kernel.dispatch(i,{bindings:this.control.bindings,x:1}),this.invalidateState(i),i.end(),this.device.submit(r.finish())}setKinematicTarget(e,t,n){if(!this.control||!this.controlSettings||!this.device||this.destroyed||!Number.isInteger(e)||this.props.bodies[e]?.mode!==`kinematic`||!t.every(Number.isFinite))throw Error(`Invalid kinematic target`);let r=X(n),i=Y(r,this.props.bodies[e].centerOfMass??[0,0,0]),a=new ArrayBuffer(64);new Float32Array(a).set([...t.map((e,t)=>e+i[t]),0],4),new Float32Array(a).set(r,8),new Uint32Array(a).set([e,1],12),this.controlSettings.write(new Uint8Array(a));let o=this.device.createCommandEncoder(),s=o.beginComputePass();this.control.kernel.dispatch(s,{bindings:this.control.bindings,x:1}),this.invalidateState(s),s.end(),this.device.submit(o.finish())}getJointStateOffset(){return Math.ceil((this.count*32+(this.broadPhase===`hierarchical-grid`?32+this.maximumPairs*8:16))/16)*16}getJointParameters(e){let t=this.props.joints?.[e];if(!t||this.destroyed)throw Error(`Invalid joint`);return structuredClone(t)}setAngularActuator(e,t,n){let r=this.findAngularActuator(e,t),i=this.props.joints[r];if(i.type!==`general`||!i.drive)throw Error(`Expected angular drive`);n.stiffness===void 0&&n.damping===void 0&&n.maximumTorque===void 0?this.setAngularDriveTargets(new Map([[r,n.angle]])):this.setJointParameters(r,{...i,drive:{...i.drive,positionTarget:n.angle,stiffness:n.stiffness??i.drive.stiffness,damping:n.damping??i.drive.damping,maximumForce:n.maximumTorque??i.drive.maximumForce}})}async readAngularActuatorTorque(e,t){let n=this.findAngularActuator(e,t);if(!this.targets||this.destroyed)throw Error(`Inactive world`);let r=await this.targets.readAsync(this.getJointStateOffset()+n*176,4);return new DataView(r.buffer,r.byteOffset,4).getFloat32(0,!0)/this.timeStep}findAngularActuator(e,t){let n=(this.props.joints??[]).flatMap((n,r)=>n.id===e&&n.type===`general`&&n.angular&&n.drive&&n.drive.mode!==`acceleration`&&n.axes[0]===t?[r]:[]);if(n.length!==1)throw Error(`Missing or ambiguous angular force drive`);return n[0]}setAngularDriveTargets(e){let t=[...this.props.joints??[]];if(!this.targets||!this.sleepStates||this.destroyed)throw Error(`Inactive world`);for(let[n,r]of e){let e=t[n];if(e?.type!==`general`||!e.angular||!e.drive||!Number.isFinite(Math.fround(r)))throw Error(`Invalid angular drive target`);Math.fround(e.drive.positionTarget??0)!==Math.fround(r)&&(t[n]={...e,drive:{...e.drive,positionTarget:r}})}let n=new Set;for(let[r,i]of e)t[r]!==this.props.joints?.[r]&&(n.add(t[r].first),n.add(t[r].second),this.targets.write(new Float32Array([i]),this.getJointStateOffset()+r*176+160));this.props.joints=t;for(let e of n)this.sleepStates.write(new Float32Array(2),e*16)}setJointParameters(e,t){this.setJointParameterEdits([{index:e,parameters:t}])}setJointParameterEdits(e){for(let{index:t,parameters:n}of e)this.validateJointParameters(t,n);for(let{index:t,parameters:n}of e)this.writeJointParameters(t,n)}validateJointParameters(e,t){let n=this.props.joints?.[e];if(!n||!this.targets||this.destroyed||n.type!==t.type||n.first!==t.first||n.second!==t.second||JSON.stringify(n.firstFrame)!==JSON.stringify(t.firstFrame)||JSON.stringify(n.secondFrame)!==JSON.stringify(t.secondFrame))throw Error(`Joint topology must remain unchanged`);Dt([t],this.props.bodies,this.solver)}writeJointParameters(e,t){let n=[...this.props.joints];n[e]=structuredClone(t),this.props.joints=n,this.targets.write(kt(t),this.getJointStateOffset()+e*176),this.setJointEnabled(e,t.enabled!==!1)}setJointEnabled(e,t){if(!this.control||!this.controlSettings||!this.device||this.destroyed||!Number.isInteger(e)||!this.props.joints?.[e])throw Error(`Invalid joint`);let n=new ArrayBuffer(64);new Float32Array(n)[0]=+!!t,new Uint32Array(n).set([e,3],12),this.controlSettings.write(new Uint8Array(n));let r=this.device.createCommandEncoder(),i=r.beginComputePass();this.control.kernel.dispatch(i,{bindings:this.control.bindings,x:1}),this.invalidateState(i),i.end(),this.device.submit(r.finish());let a=[...this.props.joints];a[e]={...a[e],enabled:t},this.props.joints=a}wake(){if(this.destroyed||!this.device||!this.invalidation)return;let e=this.device.createCommandEncoder(),t=e.beginComputePass();this.invalidateState(t),t.end(),this.device.submit(e.finish())}readContactEvents(){if(!this.contactEvents||this.destroyed)return Promise.reject(Error(`Contact events are not enabled`));let e=this.contactSnapshotRead;if(this.eventRead&&(!e||this.eventRead.afterSnapshot===e))return this.eventRead.result;let t={afterSnapshot:e,result:this.contactEvents.readAsync().finally(()=>e).then(e=>{let t=Qt(new Uint32Array(e.buffer,e.byteOffset,e.byteLength/4),this.eventCursor);return this.eventCursor=t.sequence,t}).finally(()=>{this.eventRead===t&&(this.eventRead=null)})};return this.eventRead=t,t.result}raycast(e){return this.runQuery(e)}overlapSphere(e){return this.runQuery(e)}async castBatch(e,t={}){if(!this.device||!this.batchCast||!this.querySelection||!this.batchCastCommands||!this.batchCastResults||this.destroyed||this.queryPending)throw Error(`Batched collision casts are disabled or busy`);if(e.length>this.props.queryBatchCapacity)throw Error(`Collision cast batch exceeds capacity`);if(!e.length)return[];if(t.strategy===`indexed`&&!this.props.queryBatchIndex)throw Error(`Batched collision cast index is disabled`);let n=t.strategy===`scan`?null:this.batchCastOrder,r=t.colliderIndices?Uint32Array.from(new Set(this.validateQueryColliders(t.colliderIndices))):n?.indices??Uint32Array.from({length:this.colliderCount},(e,t)=>t),i=n?.indexedCount??0;if(n&&t.colliderIndices){r.sort((e,t)=>n.ranks[e]-n.ranks[t]);let e=r.findIndex(e=>n.ranks[e]>=n.indexedCount);i=e<0?r.length:e}let a=vt(e,this.count,r.length,i);this.queryPending=!0;try{this.batchCastCommands.write(a),r.length&&this.querySelection.write(r);let t=this.device.createCommandEncoder();if(this.batchCastIndex&&i)this.batchCastIndex.encode(t,{parameters:e.length});else{let n=t.beginComputePass();this.batchCast.kernel.dispatch(n,{bindings:this.batchCast.bindings,x:e.length}),n.end()}return this.device.submit(t.finish()),bt(await this.batchCastResults.readAsync(0,e.length*64))}finally{this.queryPending=!1}}validateQueryColliders(e){for(let t of e)if(!Number.isInteger(t)||t<0||t>=this.colliderCount)throw Error(`Invalid query collider`);return e}async runQuery(e){if(!this.device||!this.queryComputation||!this.querySettings||!this.querySelection||!this.queryOutput||this.destroyed||this.queryPending)throw Error(`Queries are disabled or busy`);let t=`origin`in e,n=t&&`radius`in e,r=t?e.origin:e.center,i=t?e.direction:[0,0,0],a=Math.hypot(...i),o=t?1:e.maximumHits??this.colliderCount;if(n&&(!Number.isFinite(e.radius)||e.radius<0)||r.length!==3||!r.every(e=>Number.isFinite(Math.fround(e)))||i.length!==3||!i.every(Number.isFinite)||(t?!Number.isFinite(a)||a===0||!Number.isFinite(e.maximumDistance)||e.maximumDistance<0:!Number.isFinite(e.radius)||e.radius<0)||!Number.isInteger(o)||o<0||o>Math.max(1,this.colliderCount)||e.excludeBody!==void 0&&(!Number.isInteger(e.excludeBody)||e.excludeBody<0||e.excludeBody>=this.count))throw Error(`Invalid collision query`);let s=e.colliderIndices??Array.from({length:this.colliderCount},(e,t)=>t),c=new Uint32Array(this.colliderStorageCount);for(let t of this.validateQueryColliders(s))this.colliders[t].body!==e.excludeBody&&(c[t]=1);this.queryPending=!0;try{let s=new ArrayBuffer(48);new Float32Array(s).set([...r,t?n?e.radius:0:e.radius,...i.map(e=>t?e/a:0),t?e.maximumDistance:1e30]),new Uint32Array(s).set([t?n?2:0:1,o,0,0],8),this.querySettings.write(new Uint8Array(s)),this.querySelection.write(c);let l=this.device.createCommandEncoder(),u=l.beginComputePass();this.queryComputation.kernel.dispatch(u,{bindings:this.queryComputation.bindings,x:Math.ceil(this.colliderStorageCount/64)}),this.queryReduction.kernel.dispatch(u,{bindings:this.queryReduction.bindings,x:1}),u.end(),this.device.submit(l.finish());let d=await this.queryOutput.readAsync(0,16+o*48),f=new Uint32Array(d.buffer,d.byteOffset,d.byteLength/4),p=new Float32Array(d.buffer,d.byteOffset,d.byteLength/4);return{hits:Array.from({length:f[0]},(e,t)=>yt(f,p,4+t*12)),totalHits:f[1],truncated:!t&&f[1]>f[0],complete:f[2]===0}}finally{this.queryPending=!1}}castSphere(e){return this.runQuery(e)}async readState(){if(!this.positions||!this.orientations||!this.velocities||!this.angularVelocities||!this.sleepStates||this.destroyed)throw Error(`Rigid-body world is not active`);let e=await Promise.all([this.positions,this.orientations,this.velocities,this.angularVelocities,this.sleepStates].map(async e=>new Float32Array((await e.readAsync()).buffer)));return Array.from({length:this.count},(t,n)=>{let r=n*4;return{position:[e[0][r],e[0][r+1],e[0][r+2]],orientation:[e[1][r],e[1][r+1],e[1][r+2],e[1][r+3]],velocity:[e[2][r],e[2][r+1],e[2][r+2]],angularVelocity:[e[3][r],e[3][r+1],e[3][r+2]],sleeping:e[4][r+1]>.5}})}readTriggerEvents(){if(!this.triggerEvents||this.destroyed)throw Error(`Triggers are disabled`);let e=this.triggerSnapshotRead;if(this.triggerRead&&(!e||this.triggerRead.afterSnapshot===e))return this.triggerRead.result;let t={afterSnapshot:e,result:this.triggerEvents.readAsync().finally(()=>e).then(e=>{let t=Bt(new Uint32Array(e.buffer,e.byteOffset,e.byteLength/4),this.triggerCursor);return this.triggerCursor=t.sequence,t}).finally(()=>{this.triggerRead===t&&(this.triggerRead=null)})};return this.triggerRead=t,t.result}resyncContactEvents(){if(!this.device||!this.contactEvents||!this.contactHistory||this.destroyed)return Promise.reject(Error(`Contact events are not enabled`));if(this.contactSnapshotRead)return this.contactSnapshotRead;let e=this.eventRead?.result.catch(()=>void 0),t=en(this.device,this.contactEvents,this.contactHistory,(e,t)=>{let n=[];for(let e=0;e<t.length;e+=4){if(t[e+2]===0)continue;let r=t[e],i=t[e+1];n.push({colliders:[r,i],bodies:[this.colliders[r].body,this.colliders[i].body]})}return{...e,contacts:n}});return this.contactSnapshotRead=t.finally(()=>e).then(e=>(this.eventCursor=e.sequence,e)).finally(()=>{this.contactSnapshotRead=null}),this.contactSnapshotRead}resyncTriggerEvents(){if(!this.device||!this.triggerEvents||!this.triggerHistory||this.destroyed)return Promise.reject(Error(`Triggers are disabled`));if(this.triggerSnapshotRead)return this.triggerSnapshotRead;let{buffer:e,groups:t}=this.triggerHistory,n=this.triggerRead?.result.catch(()=>void 0),r=en(this.device,this.triggerEvents,e,(e,n)=>{let r=[];for(let e=0;e<n.length;e+=4)n[e]&1&&r.push({trigger:t[e],body:t[e+1],triggerCollider:n[e+1],collider:n[e+2]});return{...e,overlaps:r}});return this.triggerSnapshotRead=r.finally(()=>n).then(e=>(this.triggerCursor=e.sequence,e)).finally(()=>{this.triggerSnapshotRead=null}),this.triggerSnapshotRead}get eventReadsPending(){return!!(this.eventRead||this.triggerRead||this.contactSnapshotRead||this.triggerSnapshotRead)}getSnapshotBuffers(e=!0){return this.ownedBuffers.filter(t=>e||!t.id.startsWith(`${this.id}-checkpoint-`))}createGPUCheckpoint(t={}){if(!this.device||this.destroyed)throw Error(`Checkpoint requires an attached world`);let n=this.device,r=this.getSnapshotBuffers(t.includeRollbackScratch),i=[],a=!1,o=!1,s=[...this.worldOrigin],c=structuredClone(this.props.joints),l=structuredClone(this.props.bodies),u=0,d=0,f=this.terrainRevision,p=this.terrainAtlas?.snapshot();try{for(let t of r)i.push(n.createBuffer({id:`${t.id}-recovery`,byteLength:t.byteLength,usage:e.COPY_SRC|e.COPY_DST}))}catch(e){for(let e of i)e.destroy();throw e}let m=e=>{if(a||this.destroyed||this.queryPending||this.eventReadsPending)throw Error(`Checkpoint requires an idle live world`);let t=n.createCommandEncoder();for(let[n,a]of r.entries())t.copyBufferToBuffer({sourceBuffer:e?i[n]:a,destinationBuffer:e?a:i[n],size:a.byteLength});n.submit(t.finish())},h=structuredClone(this.colliderShapeScales),g=structuredClone(this.props.publicationBounds),_={byteLength:i.reduce((e,t)=>e+t.byteLength,0),save:()=>{m(!1),s=[...this.worldOrigin],c=structuredClone(this.props.joints),l=structuredClone(this.props.bodies),h=structuredClone(this.colliderShapeScales),g=structuredClone(this.props.publicationBounds),u=this.eventCursor,d=this.triggerCursor,f=this.terrainRevision,p=this.terrainAtlas?.snapshot(),o=!0},restore:()=>{if(!o)throw Error(`Checkpoint has not been saved`);m(!0),this.worldOrigin=[...s],this.props.joints=structuredClone(c),this.props.bodies=structuredClone(l),this.restoreColliderDefinitions(),this.colliderShapeScales=structuredClone(h),this.props.publicationBounds=structuredClone(g),this.eventCursor=u,this.triggerCursor=d,this.terrainRevision=f,p&&this.terrainAtlas.restore(p.leases,(e,t,n)=>p.payloads.get(n))},destroy:()=>{if(!a){a=!0;for(let e of i)e.destroy();this.gpuCheckpoints.delete(_)}}};return this.gpuCheckpoints.add(_),_}async captureState(e={}){if(!this.device||this.destroyed||this.queryPending||this.eventReadsPending)throw Error(`Capture requires an idle attached world`);return{version:1,origin:[...this.worldOrigin],includeRollbackScratch:e.includeRollbackScratch!==!1,props:structuredClone(this.props),colliderShapeScales:structuredClone([...this.colliderShapeScales]),contactCursor:this.eventCursor,triggerCursor:this.triggerCursor,terrainRevision:this.terrainRevision,terrainAtlasLeases:this.terrainAtlas?.getLeases(),buffers:await Promise.all(this.getSnapshotBuffers(e.includeRollbackScratch).map(async e=>({name:e.id.slice(this.id.length+1),data:new Uint8Array(await e.readAsync())})))}}restoreState(e){let t=this.getSnapshotBuffers(e.includeRollbackScratch),n=e.terrainRevision??1;if(!this.device||this.destroyed||this.queryPending||this.eventReadsPending||e.version!==1||!!e.terrainAtlasLeases!=!!this.terrainAtlas||!Number.isInteger(n)||n<1||n>16777215||e.origin!==void 0&&(e.origin.length!==3||!e.origin.every(Number.isFinite))||e.buffers.length!==t.length||ln(e.props)!==ln(this.props)||![e.contactCursor,e.triggerCursor].every(e=>Number.isInteger(e)&&e>=0&&e<=4294967295))throw Error(`Incompatible rigid-body capture`);let r=new Map(e.colliderShapeScales??[]);for(let[e,t]of r)if(this.getColliderShape(e),t.length!==3||t.some(e=>!Number.isFinite(e)||e<=0))throw Error(`Invalid captured collider scale`);for(let[n,r]of t.entries()){let t=e.buffers[n];if(t.name!==r.id.slice(this.id.length+1)||!(t.data instanceof Uint8Array)||t.data.byteLength!==r.byteLength)throw Error(`Incompatible rigid-body capture storage`)}if(this.terrainAtlas&&e.terrainAtlasLeases){let t=e.buffers.find(e=>e.name===`bodies`).data,n=new DataView(t.buffer,t.byteOffset,t.byteLength),r=this.count*48,i=0;for(let e of this.ensembleTerrainSlots)n.getFloat32(r+e*96+76,!0)>0&&i++;if(i!==e.terrainAtlasLeases.length)throw Error(`Incomplete captured terrain atlas leases`);this.terrainAtlas.restore(e.terrainAtlasLeases,(e,n)=>{let r=(this.terrainAtlasWord+e)*4;return new Float32Array(t.slice(r,r+n*4).buffer)},(e,t)=>{let i=r+e*96,a=(this.terrainAtlasWord-this.terrainGeometryWord+t)/4;if(n.getFloat32(i+76,!0)<=0||n.getFloat32(i+80,!0)!==a)throw Error(`Captured terrain collider has an invalid page address`)})}for(let[n,r]of t.entries())r.write(e.buffers[n].data);this.props.joints=structuredClone(e.props.joints),this.props.bodies=structuredClone(e.props.bodies),this.props.publicationBounds=structuredClone(e.props.publicationBounds),this.restoreColliderDefinitions(),this.colliderShapeScales=structuredClone(r),this.worldOrigin=[...e.origin??[0,0,0]],this.eventCursor=e.contactCursor,this.triggerCursor=e.triggerCursor,this.terrainRevision=n}async getRecoveryProps(e={}){if(this.props.failurePolicy!==`rollback`)throw Error(`Recovery requires rollback`);if(this.props.bodies.some(e=>e.mode===`kinematic`))throw Error(`Kinematic recovery requires explicit target replay`);let t=await this.readState();return{...structuredClone(this.props),...e,bodies:this.props.bodies.map((e,n)=>{let r=t[n],i=Y(r.orientation,e.centerOfMass??[0,0,0]);return{...structuredClone(e),position:r.position.map((e,t)=>e-i[t]),orientation:r.orientation,velocity:r.velocity,angularVelocity:r.angularVelocity}})}}async readContinuousWork(){if(this.props.continuous?.mode!==`convex`)return null;let e=this.ownedBuffers.find(e=>e.id===`${this.id}-continuous-status`);if(!e)return null;let t=await e.readAsync(0,16),n=new Uint32Array(t.buffer,t.byteOffset,4),r=await this.ownedBuffers.find(e=>e.id===`${this.id}-continuous-work`).readAsync(16,16),i=new Uint32Array(r.buffer,r.byteOffset,4);return{peakSpatialTests:i[1],rounds:i[2],candidateCapacity:this.props.continuous.maximumCandidates??this.maximumPairs,peakCandidates:n[3],peakCandidateWorkgroups:Math.ceil(Math.min(n[3],this.props.continuous.maximumCandidates??this.maximumPairs)/64),impacts:n[2],incomplete:n[0]!==0}}async readSolverWork(){if(!this.parallelState||this.destroyed)return null;let e=await this.parallelState.readAsync(0,16),t=new Uint32Array(e.buffer,e.byteOffset,4),n=this.props.compactContacts!==!1;return{compacted:n,activeContacts:n?t[1]:null,awakeBodies:n?t[2]:null,awakeContacts:n?t[3]:null,bodyWorkgroups:Math.ceil((n?t[2]:this.count)/64),pairCapacity:this.maximumPairs,pairWorkgroups:Math.ceil((n?t[3]:this.maximumPairs)/64)}}async readSimulationDiagnostics(){if(!this.simulationStatistics||this.destroyed)throw Error(`Rigid-body world is not active`);return gt(new Uint32Array((await this.simulationStatistics.readAsync()).buffer))}async readCollisionDiagnostics(){if(!this.manifolds||this.destroyed)throw Error(`Rigid-body world is not active`);let e=this.meshTasks?new Uint32Array((await this.meshTasks.readAsync(0,16)).buffer):new Uint32Array(4),t=this.broadPhaseCounters?pt(new Uint32Array((await this.broadPhaseCounters.buffer.readAsync(this.broadPhaseCounters.byteOffset,32)).buffer)):void 0,n=this.broadPhase===`hierarchical-grid`?new Uint32Array((await this.targets.readAsync(this.count*32+16,4)).buffer)[0]:0;return{unresolvedQueries:e[2],triangleQueries:e[0],droppedTriangleQueries:e[1],incompleteMeshQueries:e[3],droppedManifolds:n,incompleteIslandUnions:this.parallelState?new Uint32Array((await this.parallelState.readAsync(0,4)).buffer)[0]:0,broadPhase:t}}destroy(){if(!this.destroyed){this.ensembleReset?.destroy();for(let e of this.gpuCheckpoints)e.destroy();this.destroyed=!0,this.control?.kernel.destroy(),this.invalidation?.kernel.destroy(),this.terrainWake?.kernel.destroy(),this.queryComputation?.kernel.destroy(),this.queryReduction?.kernel.destroy(),this.batchCastIndex?.destroy(),this.batchCast?.kernel.destroy();for(let e of this.ownedBuffers)e.destroy();this.ownedBuffers.length=0}}};function ln(e){return JSON.stringify({...e,id:void 0,publicationBounds:e.publicationBounds?e.publicationBounds.map(()=>!0):void 0,bodies:e.bodies.map(e=>({...e,shape:void 0,colliders:(e.colliders??[{shape:e.shape}]).map(e=>({...e,shape:e.shape?.type===`convex-hull`||e.shape?.type===`triangle-mesh`?e.shape:e.shape?.type===`height-field`?{type:e.shape.type,width:e.shape.field.width,height:e.shape.field.height}:{type:e.shape?.type},material:void 0,position:void 0,orientation:void 0})),mode:void 0,mass:void 0,centerOfMass:void 0,inertiaDiagonal:void 0,inertiaOrientation:void 0,velocity:void 0,angularVelocity:void 0,gravityFactor:void 0})),joints:e.joints?.map(e=>({type:e.type,first:e.first,second:e.second,firstFrame:e.firstFrame,secondFrame:e.secondFrame}))},(e,t)=>{if(!t||typeof t!=`object`||Array.isArray(t))return t;let n=t;return Object.fromEntries(Object.keys(n).sort().map(e=>[e,n[e]]))})}var un=class{props;validateInstance;publish;streams=new Map;slots;loads;constructor(e,t,n,r){this.props=e,this.validateInstance=n,this.publish=r,this.slots=new Set(t),this.loads=new Je(e)}async prepare(e,t){if(this.validateInstance(e),t.tiles.some(({collider:e})=>!this.slots.has(e)))throw Error(`Invalid ensemble terrain slot`);let n=this.streams.get(e);return n||(n=new qe({setHeightFieldTiles:t=>this.publish([{instance:e,edits:t}])},this.props,this.loads),this.streams.set(e,n)),n.prepare(t)}apply(e){return this.validateInstance(e),this.streams.get(e)?.apply()??!1}applyMany(e){let t=[],n=[];for(let r of new Set(e)){this.validateInstance(r);let e=this.streams.get(r),i=e?.getPreparedEdits();e&&i&&(t.push({instance:r,edits:i}),n.push(e))}t.some(({edits:e})=>e.length)&&this.publish(t);for(let e of n)e.commitPreparedWindow();return n.length}getResidentTileCount(e){return this.validateInstance(e),this.streams.get(e)?.residentTileCount??0}getTile(e,t){if(this.validateInstance(e),!this.slots.has(t))throw Error(`Invalid ensemble terrain slot`);return this.streams.get(e)?.getTile(t)??null}cancel(e){this.validateInstance(e),this.streams.get(e)?.cancel()}clear(e){this.validateInstance(e),this.streams.get(e)?.clear(),this.streams.delete(e)}release(){for(let e of this.streams.values())e.release();this.streams.clear()}},dn=class e{world;bodiesPerInstance;collidersPerInstance;terrainSlots;instances;vehiclesPerInstance;graph;encoding;destroyed=!1;preparing=!1;resetBytes=0;terrainStreamer;directTerrain=!1;minimumTerrainBytes;constructor(e){let t=e.template,n=t.bodies.reduce((e,t)=>e+(t.shape?1:t.colliders.length),0);if(!Number.isSafeInteger(e.instances)||e.instances<1||!t.bodies.length||!n||e.instances*Math.max(t.bodies.length,n)>65535||!Number.isSafeInteger(e.maximumResidentBytes)||e.maximumResidentBytes<1||t.joints?.length||t.triggers?.length||t.continuous||t.collisionPartitionSize)throw Error(`Invalid ensemble layout`);if(t.vehicle&&t.vehicles)throw Error(`Choose vehicle or vehicles`);let r=t.vehicles??(t.vehicle?[t.vehicle]:[]);this.vehiclesPerInstance=r.length,this.instances=e.instances,this.bodiesPerInstance=t.bodies.length,this.collidersPerInstance=n,this.terrainSlots=Object.freeze([...e.terrainSlots??[]]);let i=0;if(this.terrainSlots.length){let e=t.bodies.flatMap(e=>e.shape?[e.shape]:e.colliders.map(e=>e.shape));if(new Set(this.terrainSlots).size!==this.terrainSlots.length)throw Error(`Invalid ensemble terrain slots`);for(let t of this.terrainSlots){let n=e[t];if(!Number.isSafeInteger(t)||n?.type!==`height-field`||n.field.heights)throw Error(`Invalid ensemble terrain slot`);i+=4*Ve(n.field.width,n.field.height)}}this.minimumTerrainBytes=e.terrainAtlas?ot(e.terrainAtlas):i*this.instances;let a=Array.from({length:e.instances},(e,r)=>t.bodies.map(e=>e.shape?e:{...e,colliders:e.colliders.map(e=>({...e,excludedColliders:e.excludedColliders?.map(e=>e+r*n)}))})).flat();this.world=new cn({...t,bodies:a,vehicle:void 0,vehicles:Array.from({length:e.instances},(e,t)=>r.map(e=>({...e,chassis:e.chassis+t*this.bodiesPerInstance,terrainCollider:e.terrainCollider+t*n,additionalTerrainColliders:e.additionalTerrainColliders?.map(e=>e+t*n)}))).flat(),publicationBounds:t.publicationBounds?Array.from({length:e.instances},()=>t.publicationBounds).flat():void 0,broadPhase:`hierarchical-grid`,solver:`parallel`,failurePolicy:`rollback`,maximumPairs:e.maximumPairs,collisionPartitionSize:n,ensembleBodiesPerInstance:this.bodiesPerInstance,ensemblePairsPerInstance:e.maximumPairsPerInstance,ensembleTerrainAtlas:e.terrainAtlas,ensembleTerrainSlots:this.terrainSlots.length?Array.from({length:this.instances},(e,t)=>this.terrainSlots.map(e=>t*n+e)).flat():void 0})}static async create(t,r){let i=new e(r);try{if(i.minimumTerrainBytes>Math.min(t.limits.maxBufferSize,t.limits.maxStorageBufferBindingSize))throw Error(`Ensemble terrain atlas exceeds device limits`);let e=i.world.getCapacityInfo();if(i.minimumTerrainBytes>r.maximumResidentBytes||e.ownedBufferBytes+e.queryIndexScratchBytes>r.maximumResidentBytes)throw Error(`Ensemble residency budget exhausted`);let a=new n(t);if(i.world.addToGraph(a),i.graph=await a.compileAsync(),i.resetBytes=i.world.initializeEnsembleReset(),i.getStats().residentBytes>r.maximumResidentBytes)throw Error(`Ensemble residency budget exhausted`);return i}catch(e){throw i.destroy(),e}}getBodyIndex(e,t){if(this.destroyed||this.preparing||!Number.isSafeInteger(e)||e<0||e>=this.instances||!Number.isSafeInteger(t)||t<0||t>=this.bodiesPerInstance)throw Error(`Invalid ensemble body`);return e*this.bodiesPerInstance+t}getColliderIndex(e,t){if(this.getBodyIndex(e,0),!Number.isSafeInteger(t)||t<0||t>=this.collidersPerInstance)throw Error(`Invalid ensemble collider`);return e*this.collidersPerInstance+t}setHeightFieldTiles(e,t){if(this.terrainStreamer)throw Error(`Terrain slots are owned by the ensemble streamer`);this.publishTerrain([{instance:e,edits:t}]),this.directTerrain||=t.length>0}createTerrainStreamer(e){if(this.getBodyIndex(0,0),!this.terrainSlots.length||this.terrainStreamer||this.directTerrain)throw Error(`Ensemble terrain streamer unavailable`);return this.terrainStreamer=new un(e,this.terrainSlots,e=>{this.getBodyIndex(e,0)},e=>this.publishTerrain(e)),this.terrainStreamer}publishTerrain(e){this.world.setHeightFieldTiles(e.flatMap(({instance:e,edits:t})=>{let n=this.getColliderIndex(e,0);return t.map(e=>{if(!this.terrainSlots.includes(e.collider))throw Error(`Invalid ensemble terrain slot`);return{...e,collider:n+e.collider}})}))}getVehicleIndex(e,t){if(this.getBodyIndex(e,0),!Number.isSafeInteger(t)||t<0||t>=this.vehiclesPerInstance)throw Error(`Invalid ensemble vehicle`);return e*this.vehiclesPerInstance+t}setVehicleControls(e,t,n,r,i){this.world.setVehicleControls(n,r,i,this.getVehicleIndex(e,t))}setActive(e,t){this.getBodyIndex(e,0),this.world.setEnsembleActive(e,t)}wake(e){this.getBodyIndex(e,0),this.world.wakeEnsembleInstance(e)}async reset(e){this.getBodyIndex(e,0),this.preparing=!0;try{if(!(await this.world.readSimulationDiagnostics()).complete)throw Error(`Reconstruct after shared ensemble failure`);this.world.resetEnsembleInstance(e)}finally{this.preparing=!1}}async readStatus(){let e=await this.world.readEnsembleState();return{activeInstances:e[0],activeBodies:e[0]*this.bodiesPerInstance,instances:Array.from({length:this.instances},(t,n)=>({enabled:!!e[16+n*8],active:!!e[17+n*8],acceptedSteps:e[18+n*8],rejectedSteps:e[19+n*8],sharedFailure:!!e[20+n*8],failure:e[23+n*8]?`contact-cache-capacity`:null}))}}encode(e,t=1){if(this.destroyed||this.preparing||!Number.isSafeInteger(t)||t<0||t>1024)throw Error(`Invalid ensemble step`);for(let n=0;n<t;n++)this.encoding=this.graph.encode(e,{parameters:void 0})}readWorkStatistics(){return this.world.readEnsembleWork()}inspect(){return{graph:this.graph,encoding:this.encoding}}getStats(){let{ownedBufferBytes:e,queryIndexScratchBytes:t}=this.world.getCapacityInfo(),n=this.graph.stats.physicalTransientResourceBytes+t;return{instances:this.instances,bodies:this.world.count,worldBufferBytes:e,graphTransientBytes:n,residentBytes:e+n+this.resetBytes,checkpointBytes:this.resetBytes,terrainAtlas:this.world.getTerrainAtlasStats()}}destroy(){if(!this.destroyed){if(this.preparing)throw Error(`Ensemble operation pending`);this.terrainStreamer?.release(),this.graph?.destroy(),this.world.destroy(),this.destroyed=!0}}},fn=`GPUTerrainRockfallEnsemble`,pn=1e6,mn=32767,hn=33554432,gn=2**30,_n=1e6,vn=Math.fround(.01),yn=1e4,bn=.001;function xn(e,t){ne(e,t),L(e,`grid.width`,t.width,2,pn),L(e,`grid.height`,t.height,2,pn),L(e,`grid cell count`,t.width*t.height,4,pn),i(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let[n,r,,a,o]=t.affine.map(Math.fround),s=[n,a],c=[r,o],l=Math.hypot(...s),u=Math.hypot(...c),d=n*o-a*r;H(e,`grid.affine column spacing`,l,vn,yn),H(e,`grid.affine row spacing`,u,vn,yn),H(e,`grid.affine axis sine`,Math.abs(d)/(l*u),bn,1),H(e,`grid.affine local extent`,(t.width-1)*l+(t.height-1)*u,0,_n);let f=[o/d,-r/d,-a/d,n/d],p=Math.abs(n)*(t.width-1)+Math.abs(r)*(t.height-1),m=Math.abs(a)*(t.width-1)+Math.abs(o)*(t.height-1),h=2**-20*Math.max(Math.abs(f[0])*p+Math.abs(f[1])*m,Math.abs(f[2])*p+Math.abs(f[3])*m);return H(e,`grid.affine float32 inverse error in pixels`,h,0,.25),{columnStep:s,rowStep:c,inverse:f,maximumRadius:.95*Math.abs(d)/Math.max(l,u,Math.hypot(n+r,a+o))}}function Sn(e,t,n){i(e,t!=null,`settings must supply radius and mass`);let r=k(t,[`radius`,`mass`,`releaseHeight`,`initialVelocity`,`velocityJitter`,`seed`,`gravity`,`timeStep`,`restitution`,`friction`,`damping`,`sleepAfter`,`maximumTerrainTestsPerPair`]),a=r.initialVelocity??[0,0,0];i(e,Array.isArray(a)&&a.length===3,`settings.initialVelocity must contain three components`),H(e,`settings.radius`,r.radius,Math.fround(.001),n.maximumRadius),H(e,`settings.mass`,r.mass,Math.fround(.001),1e6);let o={radius:Math.fround(r.radius),mass:Math.fround(r.mass),releaseHeight:r.releaseHeight??.02,initialVelocity:[a[0],a[1],a[2]],velocityJitter:r.velocityJitter??0,seed:r.seed??0,gravity:r.gravity??9.81,timeStep:r.timeStep??1/60,restitution:r.restitution??.2,friction:r.friction??.6,damping:r.damping??.2,sleepAfter:r.sleepAfter??.5,maximumTerrainTestsPerPair:r.maximumTerrainTestsPerPair??65536};H(e,`settings.releaseHeight`,o.releaseHeight,0,1e4);for(let[t,n]of o.initialVelocity.entries())H(e,`settings.initialVelocity[${t}]`,n,-1e3,1e3);return H(e,`settings.velocityJitter`,o.velocityJitter,0,1e3),L(e,`settings.seed`,o.seed,0,4294967295),H(e,`settings.gravity`,o.gravity,0,100),H(e,`settings.timeStep`,o.timeStep,2**-12,.25),H(e,`settings.restitution`,o.restitution,0,1),H(e,`settings.friction`,o.friction,0,1),H(e,`settings.damping`,o.damping,0,10),H(e,`settings.sleepAfter`,o.sleepAfter,0,10),L(e,`settings.maximumTerrainTestsPerPair`,o.maximumTerrainTestsPerPair,1,1048576),o}function Cn(e,t,n){i(e,Array.isArray(t),`releaseZones must be an array`),L(e,`releaseZones length`,t.length,1,Math.min(n,mn));let r=new Set,a=0;return{zones:Array.from(t,(t,o)=>{let s=`releaseZones[${o}]`;i(e,t!=null,`${s} must supply cells and realizationCount`);let c=k(t,[`cells`,`realizationCount`]);return L(e,`${s}.realizationCount`,c.realizationCount,1,mn),a+=c.realizationCount,L(e,`releaseZones total realizationCount`,a,1,mn),i(e,Array.isArray(c.cells),`${s}.cells must be an array`),L(e,`${s}.cells length`,c.cells.length,1,n-r.size),{cells:Array.from(c.cells,(t,a)=>(L(e,`${s}.cells[${a}]`,t,0,n-1),i(e,!r.has(t),`${s}.cells[${a}] must be unique across releaseZones`),r.add(t),t)),realizationCount:c.realizationCount}}),realizationCount:a}}function wn(e,t,n,r,i,a){let o=new Uint8Array(r.length),s,c=a===void 0?void 0:Math.fround(a);for(let t=0;t<r.length;t++){let n=r[t];if(!Number.isFinite(n)||n===c||i&&i[t]===0){r[t]=0;continue}s??=n;let a=n-s;H(e,`elevation relative height`,a,-1e6,_n),r[t]=a,o[t]=1}return{width:t.width,height:t.height,origin:[0,0],columnStep:n.columnStep,rowStep:n.rowStep,diagonal:`00-11`,heights:r,validity:o}}function Tn(e,t,n,r,a){i(e,t.validity[r]===1,`releaseZones cell ${r} must have a valid elevation sample`);let o=r%t.width,s=Math.floor(r/t.width),[c,l]=n.columnStep,[u,d]=n.rowStep,f=0,p=(e,n,i)=>{if(r!==e&&r!==n&&r!==i||!t.validity[e]||!t.validity[n]||!t.validity[i])return;let p=e=>{let n=e%t.width-o,i=Math.floor(e/t.width)-s;return[n*c+i*u,n*l+i*d,t.heights[e]-t.heights[r]]},[m,h,g]=p(r===e?n:e),[_,v,y]=p(r===i?n:i),b=m*v-h*_,x=(g*v-h*y)/b,S=(m*y-g*_)/b,C=(x*v-S*_)/b,w=(m*S-h*x)/b,T=C>=0&&w>=0?Math.hypot(x,S):Math.max(0,g/Math.hypot(m,h),y/Math.hypot(_,v));f=Math.max(f,a.radius*Math.hypot(1,T))};for(let e=Math.max(s-1,0);e<=Math.min(s,t.height-2);e++)for(let n=Math.max(o-1,0);n<=Math.min(o,t.width-2);n++){let r=e*t.width+n,i=r+1,a=r+t.width,o=a+1;p(r,i,o),p(r,o,a)}i(e,f>0,`releaseZones cell ${r} must belong to at least one valid terrain triangle`);let m=t.heights[r]+f+a.releaseHeight;return Math.fround(m+Math.abs(m)*2**-22)}function En(e,t,n,r,i,a){let o=new Float32Array(i*8),s=new Float32Array(i*8),[c,l]=n.columnStep,[u,d]=n.rowStep,f=0;for(let i of r){let r=i.cells.map(r=>Tn(e,t,n,r,a));for(let e=0;e<i.realizationCount;e++,f++){let[e,n,p]=le([0,0,0,se],[a.seed,f]),m=Math.floor(e*i.cells.length/2**32),h=i.cells[m],g=h%t.width,_=Math.floor(h/t.width),v=f*8;o.set([g*c+_*u,g*l+_*d,r[m],a.radius],v),s.set([a.initialVelocity[0]+(2*ce(n)-1)*a.velocityJitter,a.initialVelocity[1]+(2*ce(p)-1)*a.velocityJitter,a.initialVelocity[2],1/a.mass],v)}}return{position:o,velocity:s}}function Dn(e,t,n,r){let i=new Float32Array(13+2*n.validity.length);return i.set(e.inverse),i[4]=t.mass,i[5]=r,i.set(e.columnStep,6),i.set(e.rowStep,8),i.set([t.radius,t.timeStep,t.sleepAfter],10),i.set(n.validity,13),i.set(n.heights,13+n.validity.length),i}function On(e=!1){return`
const IN_PROGRESS: u32 = 0u;
const STOPPED: u32 = 1u;
const EXITED: u32 = 2u;
const MISSING_TERRAIN: u32 = 3u;
const UNSAFE_CROSSING: u32 = 4u;
const WALK_LIMIT: u32 = 5u;
const INVALID_MOTION: u32 = 6u;
const NO_CELL: u32 = 0xffffffffu;
const GRID_EDGE_TOLERANCE: f32 = 0.000001;
const CONTACT_TOLERANCE: f32 = 0.0025;

struct TerrainFace {
  origin: vec2f,
  height: f32,
  rise: vec2f,
  present: bool,
}
struct Segment {
  first: vec3f,
  delta: vec3f,
  firstEnergy: f32,
  lastEnergy: f32,
}
struct WalkResult {
  outcome: u32,
  cell: u32,
}

fn terrainIndex(vertex: vec2i) -> u32 {
  return u32(vertex.y) * GRID_WIDTH + u32(vertex.x);
}

fn hasElevation(cell: u32) -> bool {
  return parameters[parametersOffset + 13u + cell] != 0.0;
}

fn elevationAt(cell: u32) -> f32 {
  return parameters[parametersOffset + 13u + GRID_WIDTH * GRID_HEIGHT + cell];
}

fn worldOffset(pixel: vec2f) -> vec2f {
  let column = vec2f(parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
  let row = vec2f(parameters[parametersOffset + 8u], parameters[parametersOffset + 9u]);
  return column * pixel.x + row * pixel.y;
}

fn toGrid(position: vec3f) -> vec3f {
  let column = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let row = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  return vec3f(dot(position.xy, column), dot(position.xy, row), position.z);
}

fn gridEnd() -> vec2f {
  return vec2f(f32(GRID_WIDTH - 1u), f32(GRID_HEIGHT - 1u));
}

fn quadInGrid(quad: vec2i) -> bool {
  return all(quad >= vec2i(0)) && all(quad < vec2i(i32(GRID_WIDTH) - 1, i32(GRID_HEIGHT) - 1));
}

fn terrainFace(quad: vec2i, columnSide: bool) -> TerrainFace {
  let first = terrainIndex(quad);
  let last = first + GRID_WIDTH + 1u;
  let middle = first + select(GRID_WIDTH, 1u, columnSide);
  if (!hasElevation(first) || !hasElevation(middle) || !hasElevation(last)) {
    return TerrainFace(vec2f(0.0), 0.0, vec2f(0.0), false);
  }
  let low = elevationAt(first);
  let high = elevationAt(last);
  let between = elevationAt(middle);
  let rise = select(vec2f(high - between, between - low), vec2f(between - low, high - between), columnSide);
  return TerrainFace(vec2f(quad), low, rise, true);
}

// On a shared edge or vertex, any incident available face owns the same interpolated edge height.
fn faceAt(pixel: vec2f) -> TerrainFace {
  let upperQuad = vec2i(floor(pixel + vec2f(GRID_EDGE_TOLERANCE)));
  let touchesBoundary = abs(pixel - vec2f(upperQuad)) <= vec2f(GRID_EDGE_TOLERANCE);
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      if ((rowOffset == 1 && !touchesBoundary.y) ||
          (columnOffset == 1 && !touchesBoundary.x)) { continue; }
      let quad = upperQuad - vec2i(columnOffset, rowOffset);
      if (!quadInGrid(quad)) { continue; }
      let local = pixel - vec2f(quad);
      if (local.x + GRID_EDGE_TOLERANCE >= local.y) {
        let face = terrainFace(quad, true);
        if (face.present) { return face; }
      }
      if (local.y + GRID_EDGE_TOLERANCE >= local.x) {
        let face = terrainFace(quad, false);
        if (face.present) { return face; }
      }
    }
  }
  return TerrainFace(vec2f(0.0), 0.0, vec2f(0.0), false);
}

fn cellAt(pixel: vec2f) -> u32 {
  return terrainIndex(vec2i(floor(clamp(pixel, vec2f(0.0), gridEnd()) + vec2f(0.5))));
}

fn recordCell(realization: u32, cell: u32, previousCell: u32, energy: f32) {
  let cellWord = cellLedgerOffset + 4u * cell;
  if (cell != previousCell) {
    let visitationWord = visitationOffset + cell * VISIT_WORDS_PER_CELL + (realization >> 5u);
    let bit = 1u << (realization & 31u);
    let previouslyVisited = atomicOr(&visitation[visitationWord], bit);
    if ((previouslyVisited & bit) == 0u) {
      atomicAdd(&cellLedger[cellWord], 1u);
    }
    atomicAdd(&cellLedger[cellWord + 1u], 1u);
  }
  // Finite nonnegative float32 values sort by their unsigned bit patterns.
  atomicMax(&cellLedger[cellWord + 2u], bitcast<u32>(energy));
}

fn aboveSurface(face: TerrainFace, position: vec3f) -> bool {
  // Compare relative heights to avoid re-adding a large shared elevation datum.
  let heightOverVertex = position.z - face.height;
  let surfaceRise = dot(position.xy - face.origin, face.rise);
  return heightOverVertex - surfaceRise >= -CONTACT_TOLERANCE;
}

fn walkPiece(
  segment: Segment, firstTime: f32, lastTime: f32, realization: u32, cell: u32, publish: bool
) -> WalkResult {
  let midpoint = segment.first.xy + segment.delta.xy * ((firstTime + lastTime) * 0.5);
  if (any(midpoint < -vec2f(GRID_EDGE_TOLERANCE)) ||
      any(midpoint > gridEnd() + vec2f(GRID_EDGE_TOLERANCE))) {
    return WalkResult(EXITED, cell);
  }
  let nextCell = cellAt(midpoint);
  let face = faceAt(clamp(midpoint, vec2f(0.0), gridEnd()));
  if (!hasElevation(nextCell) || !face.present) {
    return WalkResult(MISSING_TERRAIN, cell);
  }

  if (!publish) {
    // On this interval both heights are linear on the same triangle. Their extrema occur at
    // the interval ends, including the diagonal and grid boundaries checked by the walk.
    if (!aboveSurface(face, segment.first + segment.delta * firstTime) ||
        !aboveSurface(face, segment.first + segment.delta * lastTime)) {
      return WalkResult(UNSAFE_CROSSING, cell);
    }
  } else {
    let energyRise = segment.lastEnergy - segment.firstEnergy;
    let peakTime = select(firstTime, lastTime, energyRise >= 0.0);
    let peakEnergy = segment.firstEnergy + energyRise * peakTime;
    recordCell(realization, nextCell, cell, max(0.0, peakEnergy));
  }
  return WalkResult(IN_PROGRESS, nextCell);
}

fn nextGridLine(position: f32, delta: f32) -> f32 {
  // Half-grid lines include both raster cell boundaries and integer collider-quad edges.
  return select(ceil(position * 2.0) - 1.0, floor(position * 2.0) + 1.0, delta > 0.0) * 0.5;
}

fn crossingTime(position: f32, delta: f32, line: f32) -> f32 {
  if (delta == 0.0) { return 2.0; }
  return (line - position) / delta;
}

${kn(e?`clipped`:`discrete`)}

fn supportVertex(vertex: vec2i, center: vec3f) -> vec3f {
  return vec3f(worldOffset(vec2f(vertex) - center.xy), elevationAt(terrainIndex(vertex)) - center.z);
}

fn edgeDistanceSquared(first: vec3f, second: vec3f) -> f32 {
  let edge = second - first;
  let point = first + edge * clamp(-dot(first, edge) / dot(edge, edge), 0.0, 1.0);
  if (point.z > CONTACT_TOLERANCE) { return 1e30; }
  return dot(point, point);
}

fn touchesFace(quad: vec2i, columnSide: bool, center: vec3f, toleranceSquared: f32) -> bool {
  if (!terrainFace(quad, columnSide).present) { return false; }
  let first = supportVertex(quad, center);
  let second = supportVertex(quad + select(vec2i(0, 1), vec2i(1, 0), columnSide), center);
  let third = supportVertex(quad + vec2i(1), center);
  let normal = normalize(cross(second - first, third - first));
  let distance = dot(first, normal);
  let projection = distance * normal;
  if (projection.z <= CONTACT_TOLERANCE &&
      dot(cross(second - first, projection - first), normal) >= 0.0 &&
      dot(cross(third - second, projection - second), normal) >= 0.0 &&
      dot(cross(first - third, projection - third), normal) >= 0.0 &&
      distance * distance <= toleranceSquared) {
    return true;
  }
  return min(min(edgeDistanceSquared(first, second), edgeDistanceSquared(second, third)),
    edgeDistanceSquared(third, first)) <= toleranceSquared;
}

fn hasTerrainSupport(center: vec3f) -> bool {
  let radius = parameters[parametersOffset + 10u] + CONTACT_TOLERANCE;
  let base = vec2i(floor(center.xy));
  // The radius is smaller than the perpendicular spacing of both families of grid lines.
  // The tolerance only classifies contact with the local 3 × 3 neighborhood.
  for (var row = -1; row <= 1; row++) {
    for (var column = -1; column <= 1; column++) {
      let quad = base + vec2i(column, row);
      if (quadInGrid(quad) &&
          (touchesFace(quad, true, center, radius * radius) ||
           touchesFace(quad, false, center, radius * radius))) { return true; }
    }
  }
  return false;
}
`}On();function kn(e){let t=e===`swept`,n=t?`fn walkSweptSegment(segment: Segment, worldFirst: vec3f, worldLast: vec3f, previousCell: u32) -> SweptWalkResult {`:`fn walkSegment(segment: Segment, realization: u32, previousCell: u32, publish: bool${e===`clipped`?`, stopTime: f32`:``}) -> WalkResult {`,r=e===`clipped`?`stopTime`:`1.0`,i=t?`MAXIMUM_SWEEP_ITERATIONS`:`256u`,a=e=>t?`sweepPiece(segment, worldFirst, worldLast, firstTime, ${e}, cell)`:`walkPiece(segment, firstTime, ${e}, realization, cell, publish)`,o=e=>t?`noSweptContact(${e}, cell, firstTime)`:`WalkResult(${e}, cell)`;return`
${n}
  var columnLine = nextGridLine(segment.first.x, segment.delta.x);
  var rowLine = nextGridLine(segment.first.y, segment.delta.y);
  let columnStep = select(-0.5, 0.5, segment.delta.x > 0.0);
  let rowStep = select(-0.5, 0.5, segment.delta.y > 0.0);
  var firstTime = 0.0;
  var cell = previousCell;
  for (var interval = 0u; interval < ${i}; interval++) {
    let columnTime = crossingTime(segment.first.x, segment.delta.x, columnLine);
    let rowTime = crossingTime(segment.first.y, segment.delta.y, rowLine);
    let lastTime = min(${r}, min(columnTime, rowTime));
    if (lastTime > firstTime) {
      let midpoint = segment.first.xy + segment.delta.xy * ((firstTime + lastTime) * 0.5);
      let quad = floor(midpoint);
      let diagonalTime = crossingTime(
        segment.first.y - segment.first.x, segment.delta.y - segment.delta.x, quad.y - quad.x
      );
      if (diagonalTime > firstTime && diagonalTime < lastTime) {
        let firstPiece = ${a(`diagonalTime`)};
        if (firstPiece.outcome != IN_PROGRESS) { return firstPiece; }
        cell = firstPiece.cell;
        firstTime = diagonalTime;
      }
      let lastPiece = ${a(`lastTime`)};
      if (lastPiece.outcome != IN_PROGRESS) { return lastPiece; }
      cell = lastPiece.cell;
      firstTime = lastTime;
    }
    if (lastTime >= ${r}) { return ${o(`IN_PROGRESS`)}; }
    if (columnTime <= rowTime) { columnLine += columnStep; }
    if (rowTime <= columnTime) { rowLine += rowStep; }
  }
  return ${o(`WALK_LIMIT`)};
}
`}var An=`const SWEPT_CONTACT: u32 = 7u;`,jn=`
override MAXIMUM_SWEEP_ITERATIONS: u32;
${An}
const NO_CONTACT_TIME: f32 = 2.0;
// Allow a few f32 rounding units at a tangent discriminant. Clamp only the root.
const SWEEP_TANGENCY_ROUNDING: f32 = 0.00000095367431640625;

struct SweepHit {
  time: f32,
  point: vec3f,
}

struct SweptWalkResult {
  outcome: u32,
  cell: u32,
  verifiedTime: f32,
  hit: SweepHit,
}

struct SweepCenters {
  first: vec3f,
  last: vec3f,
}

fn noContact() -> SweepHit {
  return SweepHit(NO_CONTACT_TIME, vec3f(0.0));
}

fn noSweptContact(outcome: u32, cell: u32, verifiedTime: f32) -> SweptWalkResult {
  return SweptWalkResult(outcome, cell, verifiedTime, noContact());
}

// Anchor interpolation at the nearer endpoint. A small final clearance must not
// be reconstructed by cancelling a long rounded displacement against the start.
fn sweepPosition(centers: SweepCenters, time: f32) -> vec3f {
  if (time <= 0.5) { return centers.first + time * (centers.last - centers.first); }
  return centers.last + (1.0 - time) * (centers.first - centers.last);
}

// First intersection of the moving offset with a ball at the origin. In the
// edge case both vectors have already been projected perpendicular to the edge.
fn sweepRadiusEntry(firstOffset: vec3f, lastOffset: vec3f, radiusSquared: f32) -> f32 {
  if (dot(firstOffset, firstOffset) <= radiusSquared * (1.0 + SWEEP_TANGENCY_ROUNDING)) { return 0.0; }
  let movement = lastOffset - firstOffset;
  let speed = length(movement);
  if (speed == 0.0) { return NO_CONTACT_TIME; }
  let direction = movement / speed;
  let closestDistance = -dot(firstOffset, direction);
  if (closestDistance <= 0.0) { return NO_CONTACT_TIME; }
  let perpendicular = firstOffset + closestDistance * direction;
  let halfChordSquared = radiusSquared - dot(perpendicular, perpendicular);
  if (halfChordSquared < -radiusSquared * SWEEP_TANGENCY_ROUNDING) { return NO_CONTACT_TIME; }
  // Avoid subtracting almost equal squared distances to compute the discriminant.
  let time = max(0.0, closestDistance - sqrt(max(0.0, halfChordSquared))) / speed;
  if (time >= 1.0) {
    return select(NO_CONTACT_TIME, 1.0, dot(lastOffset, lastOffset) <= radiusSquared);
  }
  return time;
}

fn sweepVertex(vertex: vec3f, centers: SweepCenters, radiusSquared: f32, best: SweepHit) -> SweepHit {
  let time = sweepRadiusEntry(centers.first - vertex, centers.last - vertex, radiusSquared);
  if (time <= 1.0 && time < best.time) { return SweepHit(time, vertex); }
  return best;
}

fn sweepEdge(first: vec3f, edge: vec3f, centers: SweepCenters, radiusSquared: f32, best: SweepHit) -> SweepHit {
  let edgeLength = length(edge);
  let direction = edge / edgeLength;
  let firstOffset = centers.first - first;
  let lastOffset = centers.last - first;
  let time = sweepRadiusEntry(
    firstOffset - dot(firstOffset, direction) * direction,
    lastOffset - dot(lastOffset, direction) * direction,
    radiusSquared
  );
  if (time <= 1.0 && time < best.time) {
    let alongEdge = dot(sweepPosition(centers, time) - first, direction);
    if (alongEdge >= 0.0 && alongEdge <= edgeLength) {
      return SweepHit(time, first + alongEdge * direction);
    }
  }
  return best;
}

fn sweepFace(
  firstEdge: vec3f, secondEdge: vec3f, diagonalEdge: vec3f, centers: SweepCenters, radius: f32
) -> SweepHit {
  let normal = normalize(cross(firstEdge, secondEdge));
  let initialDistance = dot(centers.first, normal);
  var time = 0.0;
  var distanceAtHit = initialDistance;
  if (abs(initialDistance) > radius) {
    let side = select(-1.0, 1.0, initialDistance > 0.0);
    // Measure signed clearances independently at both endpoints before finding the root.
    let firstGap = abs(initialDistance) - radius;
    let lastGap = side * dot(centers.last, normal) - radius;
    if (lastGap > 0.0) { return noContact(); }
    time = firstGap / (firstGap - lastGap);
    distanceAtHit = side * radius;
  }
  let projection = sweepPosition(centers, time) - distanceAtHit * normal;
  if (dot(cross(firstEdge, projection), normal) >= 0.0 &&
      dot(cross(secondEdge, projection - firstEdge), normal) >= 0.0 &&
      dot(cross(-diagonalEdge, projection - diagonalEdge), normal) >= 0.0) {
    return SweepHit(time, projection);
  }
  return noContact();
}

fn sweepTriangle(quad: vec2i, columnSide: bool, worldCenters: SweepCenters, radius: f32) -> SweepHit {
  let firstIndex = terrainIndex(quad);
  let secondIndex = firstIndex + select(GRID_WIDTH, 1u, columnSide);
  let thirdIndex = firstIndex + GRID_WIDTH + 1u;
  if (!hasElevation(firstIndex) || !hasElevation(secondIndex) || !hasElevation(thirdIndex)) {
    return noContact();
  }
  let firstHeight = elevationAt(firstIndex);
  let secondHeight = elevationAt(secondIndex);
  let thirdHeight = elevationAt(thirdIndex);
  let lowest = min(firstHeight, min(secondHeight, thirdHeight));
  let highest = max(firstHeight, max(secondHeight, thirdHeight));
  if (min(worldCenters.first.z - highest, worldCenters.last.z - highest) > radius ||
      min(lowest - worldCenters.first.z, lowest - worldCenters.last.z) > radius) { return noContact(); }

  // Measure both centers from the same triangle vertex and form edges directly from the affine.
  let origin = vec3f(worldOffset(vec2f(quad)), firstHeight);
  let centers = SweepCenters(worldCenters.first - origin, worldCenters.last - origin);
  let middleStep = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), columnSide);
  let firstEdge = vec3f(worldOffset(middleStep), secondHeight - firstHeight);
  let secondEdge = vec3f(worldOffset(vec2f(1.0) - middleStep), thirdHeight - secondHeight);
  let diagonalEdge = vec3f(worldOffset(vec2f(1.0)), thirdHeight - firstHeight);
  let radiusSquared = radius * radius;

  // The sphere-offset triangle consists of a face slab, three edge cylinders
  // and three vertex balls. Keep the earliest entry, including tangent roots.
  var best = sweepFace(firstEdge, secondEdge, diagonalEdge, centers, radius);
  best = sweepEdge(vec3f(0.0), firstEdge, centers, radiusSquared, best);
  best = sweepEdge(firstEdge, secondEdge, centers, radiusSquared, best);
  best = sweepEdge(diagonalEdge, -diagonalEdge, centers, radiusSquared, best);
  best = sweepVertex(vec3f(0.0), centers, radiusSquared, best);
  best = sweepVertex(firstEdge, centers, radiusSquared, best);
  best = sweepVertex(diagonalEdge, centers, radiusSquared, best);
  if (best.time <= 1.0) { best.point += origin; }
  return best;
}

fn sweepPiece(
  segment: Segment, worldFirst: vec3f, worldLast: vec3f, firstTime: f32, lastTime: f32, cell: u32
) -> SweptWalkResult {
  let checked = walkPiece(segment, firstTime, lastTime, 0u, cell, false);
  // An exit or gap excludes the open interval. Its starting point is still included,
  // so a sphere already touching a boundary face can report contact at that time.
  let observationEnds = checked.outcome == EXITED || checked.outcome == MISSING_TERRAIN;
  let endTime = select(lastTime, firstTime, observationEnds);
  let middleTime = (firstTime + endTime) * 0.5;
  let base = vec2i(floor(segment.first.xy + segment.delta.xy * middleTime));
  let worldPath = SweepCenters(worldFirst, worldLast);
  let centers = SweepCenters(sweepPosition(worldPath, firstTime), sweepPosition(worldPath, endTime));
  let radius = parameters[parametersOffset + 10u];
  var best = noContact();
  // Each piece lies within one quad. The metric radius reaches less than one
  // grid line in either inverse-affine coordinate. One extra quad on each side
  // covers the admitted inverse-transform error near an integer boundary.
  for (var row = -2; row <= 2; row++) {
    for (var column = -2; column <= 2; column++) {
      let quad = base + vec2i(column, row);
      if (!quadInGrid(quad)) { continue; }
      let columnFace = sweepTriangle(quad, true, centers, radius);
      if (columnFace.time < best.time) { best = columnFace; }
      let rowFace = sweepTriangle(quad, false, centers, radius);
      if (rowFace.time < best.time) { best = rowFace; }
    }
  }
  if (best.time <= 1.0) {
    let time = clamp(firstTime + (endTime - firstTime) * best.time, firstTime, endTime);
    return SweptWalkResult(SWEPT_CONTACT, checked.cell, time, SweepHit(time, best.point));
  }
  let verifiedTime = select(firstTime, endTime, checked.outcome == IN_PROGRESS);
  return noSweptContact(checked.outcome, checked.cell, verifiedTime);
}

${kn(`swept`)}
`,Mn=[`complete`,`converged`,`iterationCount`,`iterationLimitReached`,`unresolvedCount`,`invalidCount`,`approximation`];function Nn(e,t){let n=4+8*e;return t?n+1+6*e:n}var Pn=`stateOffset + 4u + 8u * REALIZATION_COUNT`,Fn=`sweepState + 1u + index * 6u`;function In(e){return`
  if (index == 0u) {
    state[stateOffset] = REALIZATION_COUNT;
    state[stateOffset + 1u] = 0u;
    state[stateOffset + 2u] = 0u;
    state[stateOffset + 3u] = 0u;
  }
  let rowWord = stateOffset + 4u + index * 8u;
  state[rowWord] = 0u;
  state[rowWord + 1u] = 0xffffffffu;
  state[rowWord + 6u] = 0u;
  ${e?`
  let sweepState = ${Pn};
  let contactWord = ${Fn};
  if (index == 0u) { state[sweepState] = 0u; }
  state[contactWord + 5u] = 0u;`:``}
`}function Ln(e){return`
${ae}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override VISIT_WORDS_PER_CELL: u32;
override INITIAL_SAMPLE: u32;
${On(e)}
${e?`override REALIZATION_COUNT: u32;\n${jn}`:``}

fn finishTrajectory(trajectoryWord: u32, bodyWord: u32, outcome: u32) {
  atomicStore(&state[trajectoryWord], outcome);
  atomicSub(&state[stateOffset], 1u);
  if (outcome >= MISSING_TERRAIN) {
    atomicAdd(&state[stateOffset + 1u], 1u);
  }
  if (outcome == INVALID_MOTION) {
    atomicAdd(&state[stateOffset + 2u], 1u);
  }
  // Published rigid-body sleep buffer: each realization owns one sphere. Freezing that
  // sphere prevents further integration and lets the ensemble scheduler retire its world.
  sleepStates[sleepStatesOffset + bodyWord + 1u] = 1.0;
}

fn motionAxisStalled(previous: f32, current: f32, velocity: f32, timeStep: f32) -> bool {
  let binade = bitcast<f32>(bitcast<u32>(previous) & 0x7f800000u);
  let halfSpacing = binade * 0.000000059604644775390625;
  // Suppress round-off in a quiet supported body's residual velocities.
  return current == previous && abs(velocity) >= 0.04 && abs(velocity * timeStep) <= halfSpacing;
}
`}function Rn(e){return`
  // Validate the entire observable part before publishing any of this step's energy. A
  // suspect underground endpoint could otherwise contaminate every earlier interval.
  let checked = walkSegment(segment, index, previousCell, false${e});
  if (checked.outcome >= UNSAFE_CROSSING ||
      (INITIAL_SAMPLE != 0u && checked.outcome == EXITED)) {
    finishTrajectory(trajectoryWord, bodyWord, max(checked.outcome, MISSING_TERRAIN));
    return;
  }
`}var zn=`
  let sweepState = ${Pn};
  let contactWord = ${Fn};
  // The initial sample and repeated poses have no swept path. A rolled-back step
  // exposes the same position and follows the existing stationary-sample route.
  if (INITIAL_SAMPLE == 0u && any(position != worldFirst)) {
    let worldDelta = position - worldFirst;
    if (!isFiniteValue(dot(worldDelta, worldDelta))) {
      finishTrajectory(trajectoryWord, bodyWord, INVALID_MOTION);
      return;
    }
    let swept = walkSweptSegment(segment, worldFirst, position, previousCell);
    if (swept.outcome == SWEPT_CONTACT) {
      let contactTime = swept.hit.time;
      if (contactTime > 0.0) {
        _ = walkSegment(segment, index, previousCell, true, contactTime);
      }
      let attemptedSlots = atomicLoad(&state[contactWord + 5u]);
      let attemptedSlotTime = (f32(attemptedSlots) + contactTime) * timeStep;
      let energyAtContact = clamp(
        segment.firstEnergy + (segment.lastEnergy - segment.firstEnergy) * contactTime,
        min(segment.firstEnergy, segment.lastEnergy), max(segment.firstEnergy, segment.lastEnergy)
      );
      atomicStore(&state[contactWord], bitcast<u32>(swept.hit.point.x));
      atomicStore(&state[contactWord + 1u], bitcast<u32>(swept.hit.point.y));
      atomicStore(&state[contactWord + 2u], bitcast<u32>(swept.hit.point.z));
      atomicStore(&state[contactWord + 3u], bitcast<u32>(attemptedSlotTime));
      atomicStore(&state[contactWord + 4u], bitcast<u32>(energyAtContact));
      finishTrajectory(trajectoryWord, bodyWord, SWEPT_CONTACT);
      return;
    }
    if (swept.outcome >= UNSAFE_CROSSING) {
      if (swept.outcome == WALK_LIMIT) {
        atomicStore(&state[sweepState], 1u);
        if (swept.verifiedTime > 0.0) {
          _ = walkSegment(segment, index, previousCell, true, swept.verifiedTime);
        }
      }
      finishTrajectory(trajectoryWord, bodyWord, swept.outcome);
      return;
    }
  } else {
    ${Rn(`, 1.0`)}
  }
`;function Bn(e){return`
  if (INITIAL_SAMPLE == 0u && index == 0u) {
    atomicAdd(&state[stateOffset + 3u], 1u);
  }
  let trajectoryWord = stateOffset + 4u + index * 8u;
  if (atomicLoad(&state[trajectoryWord]) != IN_PROGRESS) { return; }

  // Two vec4 rows per upstream realization, sphere first.
  let bodyWord = index * 8u;
  let position = vec3f(
    positions[positionsOffset + bodyWord],
    positions[positionsOffset + bodyWord + 1u],
    positions[positionsOffset + bodyWord + 2u]
  );
  let translation = vec3f(
    velocities[velocitiesOffset + bodyWord],
    velocities[velocitiesOffset + bodyWord + 1u],
    velocities[velocitiesOffset + bodyWord + 2u]
  );
  let rotation = vec3f(
    angularVelocities[angularVelocitiesOffset + bodyWord],
    angularVelocities[angularVelocitiesOffset + bodyWord + 1u],
    angularVelocities[angularVelocitiesOffset + bodyWord + 2u]
  );
  let energy = 0.5 * (
    parameters[parametersOffset + 4u] * dot(translation, translation) +
    parameters[parametersOffset + 5u] * dot(rotation, rotation)
  );
  let gridPosition = toGrid(position);
  if (!isFiniteValue(gridPosition.x) || !isFiniteValue(gridPosition.y) ||
      !isFiniteValue(gridPosition.z) || !isFiniteValue(energy)) {
    finishTrajectory(trajectoryWord, bodyWord, INVALID_MOTION);
    return;
  }

  let previousCell = atomicLoad(&state[trajectoryWord + 1u]);
  let timeStep = parameters[parametersOffset + 11u];
  var segment = Segment(gridPosition, vec3f(0.0), energy, energy);
  ${e?`var worldFirst = position;`:``}
  if (INITIAL_SAMPLE == 0u) {
    let previous = vec3f(
      bitcast<f32>(atomicLoad(&state[trajectoryWord + 2u])),
      bitcast<f32>(atomicLoad(&state[trajectoryWord + 3u])),
      bitcast<f32>(atomicLoad(&state[trajectoryWord + 4u]))
    );
    if (motionAxisStalled(previous.x, position.x, translation.x, timeStep) ||
        motionAxisStalled(previous.y, position.y, translation.y, timeStep) ||
        motionAxisStalled(previous.z, position.z, translation.z, timeStep)) {
      finishTrajectory(trajectoryWord, bodyWord, INVALID_MOTION);
      return;
    }
    let start = toGrid(previous);
    let previousEnergy = bitcast<f32>(atomicLoad(&state[trajectoryWord + 5u]));
    segment = Segment(start, gridPosition - start, previousEnergy, energy);
    ${e?`worldFirst = previous;`:``}
  }

  ${e?zn:Rn(``)}
  let recorded = walkSegment(segment, index, previousCell, true${e?`, 1.0`:``});
  if (recorded.outcome != IN_PROGRESS) {
    finishTrajectory(trajectoryWord, bodyWord, recorded.outcome);
    return;
  }

  atomicStore(&state[trajectoryWord + 1u], recorded.cell);
  atomicStore(&state[trajectoryWord + 2u], bitcast<u32>(position.x));
  atomicStore(&state[trajectoryWord + 3u], bitcast<u32>(position.y));
  atomicStore(&state[trajectoryWord + 4u], bitcast<u32>(position.z));
  atomicStore(&state[trajectoryWord + 5u], bitcast<u32>(energy));
  ${e?`if (INITIAL_SAMPLE == 0u) { atomicAdd(&state[contactWord + 5u], 1u); }`:``}

  let sleepAfter = parameters[parametersOffset + 12u];
  let nativeQuietTime = sleepStates[sleepStatesOffset + bodyWord];
  if (INITIAL_SAMPLE != 0u) {
    atomicStore(&state[trajectoryWord + 7u], bitcast<u32>(nativeQuietTime));
  } else if (sleepAfter > 0.0) {
    var quietTime = 0.0;
    let previousQuietTime = bitcast<f32>(atomicLoad(&state[trajectoryWord + 7u]));
    // Upstream advances this timer for a quiet accepted pose and restores it on rollback.
    if (nativeQuietTime > previousQuietTime &&
        dot(translation, translation) < 0.0016 && dot(rotation, rotation) < 0.0016 &&
        hasTerrainSupport(gridPosition)) {
      quietTime = bitcast<f32>(atomicLoad(&state[trajectoryWord + 6u])) + timeStep;
    }
    atomicStore(&state[trajectoryWord + 7u], bitcast<u32>(nativeQuietTime));
    atomicStore(&state[trajectoryWord + 6u], bitcast<u32>(quietTime));
    if (quietTime >= sleepAfter) {
      let cellWord = cellLedgerOffset + 4u * recorded.cell;
      atomicAdd(&cellLedger[cellWord + 3u], 1u);
      finishTrajectory(trajectoryWord, bodyWord, STOPPED);
    }
  }
`}Bn(!1);var Vn=`
  let sweepState = ${Pn};
  let contactWord = ${Fn};
  let trajectoryWord = stateOffset + 4u + index * 8u;
  let destination = positionAndTimeOffset + 4u * index;
  var contactData = vec4f(getNaN());
  var energy = getNaN();
  if (state[trajectoryWord] == SWEPT_CONTACT) {
    contactData = vec4f(
      bitcast<f32>(state[contactWord]), bitcast<f32>(state[contactWord + 1u]),
      bitcast<f32>(state[contactWord + 2u]), bitcast<f32>(state[contactWord + 3u])
    );
    energy = bitcast<f32>(state[contactWord + 4u]);
  }
  positionAndTime[destination] = contactData.x;
  positionAndTime[destination + 1u] = contactData.y;
  positionAndTime[destination + 2u] = contactData.z;
  positionAndTime[destination + 3u] = contactData.w;
  kineticEnergy[kineticEnergyOffset + index] = energy;
`,Hn=`
${oe}
override REALIZATION_COUNT: u32;
${An}
`,Un=`
${oe}
override REALIZATION_COUNT: u32;
`,Wn=`
  let cellWord = cellLedgerOffset + 4u * index;
  let usable = parameters[parametersOffset + 13u + index] != 0.0;
  validity[validityOffset + index] = select(0u, 1u, usable);
  reachProbability[reachProbabilityOffset + index] =
    select(getNaN(), f32(cellLedger[cellWord]) / f32(REALIZATION_COUNT), usable);
  maximumKineticEnergy[maximumKineticEnergyOffset + index] =
    select(getNaN(), bitcast<f32>(cellLedger[cellWord + 2u]), usable);
  passageCounts[passageCountsOffset + index] = cellLedger[cellWord + 1u];
  stoppingCounts[stoppingCountsOffset + index] = cellLedger[cellWord + 3u];
`;function Gn(e){return`
  let activeCount = state[stateOffset];
  let terminalUnresolved = state[stateOffset + 1u];
  let closed = select(0u, 1u, activeCount == 0u && terminalUnresolved == 0u);
  complete[completeOffset] = closed;
  converged[convergedOffset] = closed;
  iterationCount[iterationCountOffset] = state[stateOffset + 3u];
  iterationLimitReached[iterationLimitReachedOffset] =
    select(0u, 1u, activeCount != 0u${e?` || state[${Pn}] != 0u`:``});
  unresolvedCount[unresolvedCountOffset] = activeCount + terminalUnresolved;
  invalidCount[invalidCountOffset] = state[stateOffset + 2u];
  approximation[approximationOffset] = 1u;
`}Gn(!1);function Kn(e,t){let{id:n,width:r,height:i,realizationCount:o,maximumIterations:s,visitationWordsPerCell:c,motion:l,physicsStep:u,output:d,sweptContact:f,parameters:p}=t,m=f!==void 0,h=r*i,g=fn,_=w(e,`${n}-state`,`uint32`,Nn(o,m)),v=w(e,`${n}-cell-ledger`,`uint32`,4*h),y=w(e,`${n}-visitation`,`uint32`,h*c),b=[W(`positions`,l.positions),W(`velocities`,l.velocities),W(`angularVelocities`,l.angularVelocities),W(`sleepStates`,l.sleepStates,`read_write`)],x=Ln(m),S=Bn(m),C=(t,a)=>G(e,{id:`${n}-sample-${t}`,operation:g,variant:`sample-motion`,invocationCount:o,...a?.getGate(0),bindings:[...b,W(`parameters`,p),W(`state`,_,`atomic`),W(`cellLedger`,v,`atomic`),W(`visitation`,y,`atomic`)],declarations:x,constants:{GRID_WIDTH:r,GRID_HEIGHT:i,VISIT_WORDS_PER_CELL:c,INITIAL_SAMPLE:+(t===0),...f&&{REALIZATION_COUNT:o,MAXIMUM_SWEEP_ITERATIONS:f.maximumIterations}},body:S}),T=[de(e,{id:`${n}-clear-ledger`,operation:g,view:v,type:`u32`,value:`0u`}),de(e,{id:`${n}-clear-visitation`,operation:g,view:y,type:`u32`,value:`0u`}),G(e,{id:`${n}-start-trajectories`,operation:g,invocationCount:o,bindings:[W(`state`,_,`read_write`)],declarations:`override REALIZATION_COUNT: u32;`,constants:{REALIZATION_COUNT:o},body:In(m)}),C(0)];if(s>0){let t=ue(e,{id:`${n}-sample-dispatch`,operation:g,shapes:[[o]]});for(let r=1;r<=s;r++)T.push(G(e,{id:`${n}-arm-sample-${r}`,operation:g,invocationCount:1,bindings:[W(`state`,_),t.binding],body:`
            if (state[stateOffset] != 0u) {
              ${t.armWGSL}
            } else {
              ${t.disarmWGSL}
            }
          `}),a({id:`${n}-advance-${r}`,resources:Object.values(l).map(e=>({buffer:e,usage:`storage-read-write`})),workload:{operation:g,variant:`physics-step`,...u.workload},compile:()=>({encode:({commandEncoder:e})=>u.encode(e,r)})}),C(r,t))}return f&&T.push(G(e,{id:`${n}-publish-contact`,operation:g,invocationCount:o,bindings:[W(`state`,_),W(`positionAndTime`,f.output.positionAndTime,`read_write`),W(`kineticEnergy`,f.output.kineticEnergy,`read_write`)],declarations:Hn,constants:{REALIZATION_COUNT:o},body:Vn})),T.push(G(e,{id:`${n}-publish-rasters`,operation:g,invocationCount:h,bindings:[W(`cellLedger`,v),W(`parameters`,p),W(`validity`,d.validity,`read_write`),W(`reachProbability`,d.reachProbability,`read_write`),W(`maximumKineticEnergy`,d.maximumKineticEnergy,`read_write`),W(`passageCounts`,d.passageCounts,`read_write`),W(`stoppingCounts`,d.stoppingCounts,`read_write`)],declarations:Un,constants:{REALIZATION_COUNT:o},body:Wn}),G(e,{id:`${n}-publish-status`,operation:g,invocationCount:1,bindings:[W(`state`,_),...Mn.map(e=>W(e,d.status[e],`read_write`))],...m&&{declarations:`override REALIZATION_COUNT: u32;`,constants:{REALIZATION_COUNT:o}},body:Gn(m)})),T}var qn=[`reachProbability`,`maximumKineticEnergy`,`passageCounts`,`stoppingCounts`,`validity`],Jn={coordinateSpace:`planar`,metric:`native`,units:`meters`},Yn=class e{graph;plan;ensemble;checkpoint;parameters;launch;motion;id;realizationCount;estimatedCommandNodeCount;resettingInstance=!1;constructor(e,t,n,r,i,a,o,s){this.graph=e,this.plan=t,this.ensemble=n,this.checkpoint=r,this.parameters=i,this.launch=a,this.motion=o,this.id=t.id,this.realizationCount=t.realizationCount,this.estimatedCommandNodeCount=s}static async create(t,n){let{id:r,grid:a,cellCount:o,basis:s,settings:c,realizationCount:l,zones:u,elevation:d,source:f,maskSource:p,maximumIterations:m,maximumResidentBytes:h,analysisByteLength:g,output:_,sweptContact:v,visitationWordsPerCell:y,scratchByteLengths:b}=Xn(t,n),{device:x}=t,[S,C]=await Promise.all([U(f,d.storage.values.byteOffset,`float32`,o),p&&d.validity?U(p,d.validity.byteOffset,`uint32`,o):void 0]),w=wn(r,a,s,S,C,d.noDataValue),T=En(r,w,s,u,l,c),E={type:`sphere`,radius:c.radius},[D,O,k]=Re(c.mass,E),A=[Math.fround(D),Math.fround(O),Math.fround(k)],j,M,N;try{j=await dn.create(x,{template:{id:`${r}-physics`,bodies:[{shape:E,position:[0,0,0],mass:c.mass,inertiaDiagonal:A,friction:c.friction,restitution:c.restitution},{shape:{type:`height-field`,field:{width:a.width,height:a.height}},position:[0,0,0],mode:`static`,mass:0,friction:c.friction,restitution:c.restitution}],gravity:[0,0,-c.gravity],timeStep:c.timeStep,linearDamping:c.damping,angularDamping:c.damping,sleepAfter:0,maximumMeshTraversalTestsPerPair:c.maximumTerrainTestsPerPair,eventCapacity:0,enableQueries:!1},instances:l,terrainSlots:[1],terrainAtlas:[{width:a.width,height:a.height,pages:1}],maximumPairs:2**Math.ceil(Math.log2(Math.max(64,4*l))),maximumPairsPerInstance:4,maximumResidentBytes:h-g});let n=j.inspect().graph.stats.nodeOrder.length,u=6+Number(v!==void 0)+m*(3+n);V(r,u);let d=j.getStats(),f=g+d.residentBytes+d.worldBufferBytes;i(r,f<=h,`maximumResidentBytes must allow ${f} bytes for the solver, reset and analysis (got ${h})`);let p=j,S=Array.from({length:l},(e,t)=>({collider:p.getColliderIndex(t,1),field:w}));j.world.setHeightFieldTiles(S);let{positions:C,velocities:D,angularVelocities:O,sleepStates:k}=j.world;return i(r,C!==null&&D!==null&&O!==null&&k!==null,`physics ensemble must publish position, velocity, angular velocity and sleep buffers`),C.write(T.position),D.write(T.velocity),M=j.world.createGPUCheckpoint({includeRollbackScratch:!1}),M.save(),N=new B(x,{id:`${r}-parameters`,format:`float32`,length:13+2*o,values:Dn(s,c,w,A[0])}),new e(t,{id:r,grid:a,realizationCount:l,maximumIterations:m,visitationWordsPerCell:y,scratchByteLengths:b,output:_,sweptContact:v},j,M,N,T,{positions:C,velocities:D,angularVelocities:O,sleepStates:k},u)}catch(e){try{N?.destroy(),M?.destroy()}finally{j?.destroy()}throw e instanceof Error&&e.message.startsWith(r)?e:Error(`${r} physics preparation failed for grid, releaseZones and maximumResidentBytes: ${String(e)}`,{cause:e})}}getCommandNodes(e){let{id:t,realizationCount:n,plan:r}=this;i(t,e===this.graph,`output views must belong to the preparation graph`);for(let{name:n,bytes:i}of[{name:`visitation`,bytes:r.scratchByteLengths.visitation},{name:`cell ledger`,bytes:r.scratchByteLengths.cellLedger},{name:`trajectory state`,bytes:r.scratchByteLengths.trajectoryState}])P(e.device,t,n,i,`reduce grid or releaseZones sizes`);let a=(r,i)=>z(e,`${t}-${r}`,i,`float32x4`,2*n),o=this.ensemble.inspect().graph.preflight;return Kn(e,{id:t,width:r.grid.width,height:r.grid.height,realizationCount:n,maximumIterations:r.maximumIterations,visitationWordsPerCell:r.visitationWordsPerCell,output:r.output,sweptContact:r.sweptContact,parameters:this.parameters.importToGraph(e),motion:{positions:a(`positions`,this.motion.positions),velocities:a(`velocities`,this.motion.velocities),angularVelocities:a(`angular-velocities`,this.motion.angularVelocities),sleepStates:a(`sleep-states`,this.motion.sleepStates)},physicsStep:{workload:{commandCount:o.commandCount,maximumWorkgroupCount:o.maximumWorkgroupCount,maximumInvocationCount:o.maximumInvocationCount,readByteLength:o.readByteLength,writeByteLength:o.writeByteLength},encode:e=>this.ensemble.encode(e)}})}reset(){i(this.id,!this.resettingInstance,`reset requires the pending resetInstance to finish`),this.checkpoint.restore()}async resetInstance(e){L(this.id,`resetInstance instance`,e,0,this.realizationCount-1),i(this.id,!this.resettingInstance,`resetInstance requires the pending resetInstance to finish`),this.resettingInstance=!0;try{let t=4*this.ensemble.getBodyIndex(e,0);await this.ensemble.reset(e),this.motion.positions.write(this.launch.position.subarray(t,t+4),t*4),this.motion.velocities.write(this.launch.velocity.subarray(t,t+4),t*4)}catch(t){throw Error(`${this.id} resetInstance ${e} failed: ${String(t)}`,{cause:t})}finally{this.resettingInstance=!1}}readSolverStatus(){return this.ensemble.readStatus()}destroy(){i(this.id,!this.resettingInstance,`destroy requires the pending resetInstance to finish`);try{this.parameters.destroy()}finally{this.ensemble.destroy()}}};function Xn(t,n){let r=k(n,[`id`,`grid`,`cellSizeMode`,`spatialContext`,`elevation`,`releaseZones`,`settings`,`maximumIterations`,`sweptContact`,`maximumResidentBytes`,`output`]),a=r.id??`GPUTerrainRockfallEnsemble`;i(fn,typeof a==`string`&&a.length>0,`id must be nonempty`),i(a,r.grid!=null&&Array.isArray(r.grid.affine),`grid.affine must contain six finite coefficients`);let o=re(r.grid),s=xn(a,o),c=o.width*o.height;i(a,(r.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform with horizontal ground coordinates in meters`);let l=M(`${a} spatialContext`,r.spatialContext??Jn,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`meters`],measure:`distance`}),u=l.frame,d=u?.unit??(u?.crs?N(u.crs):void 0);i(a,d===void 0||d.metersPerUnit===1,`spatialContext.frame must use meters`),ie(a,o.coordinateReferenceSystem,{...l,units:`meters`});let f=Sn(a,r.settings,s),{zones:p,realizationCount:m}=Cn(a,r.releaseZones,c),{maximumIterations:h}=r;L(a,`maximumIterations`,h,0,512);let g;if(r.sweptContact!==void 0){i(a,r.sweptContact!==null&&typeof r.sweptContact==`object`&&!Array.isArray(r.sweptContact),`sweptContact must be an options object with maximumIterations in [1, 256]`);let e=k(r.sweptContact,[`maximumIterations`]);g=e.maximumIterations===void 0?256:e.maximumIterations,L(a,`sweptContact.maximumIterations`,g,1,256)}i(a,r.elevation!=null,`elevation must supply a packed float32 buffer band`);let _=k(r.elevation,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);i(a,typeof _.id==`string`&&_.id.length>0,`elevation.id must be nonempty`),i(a,_.storage!=null,`elevation.storage must supply a packed float32 buffer`);let v=k(_.storage,[`kind`,`values`]);i(a,_.format===`float32`&&v.kind===`buffer`,`elevation must have float32 buffer storage`),i(a,(_.scale??1)===1&&(_.offset??0)===0,`elevation.scale and elevation.offset must be 1 and 0, respectively`),_.noDataValue!==void 0&&!Number.isNaN(_.noDataValue)&&H(a,`elevation.noDataValue`,_.noDataValue);let y={..._,storage:v};i(a,r.output!=null,`output must supply the raster and status views`);let b=k(r.output,[...qn,`status`,`contact`]),x;g===void 0?i(a,b.contact===void 0,`output.contact requires sweptContact`):(i(a,b.contact!=null&&typeof b.contact==`object`,`output.contact must supply positionAndTime and kineticEnergy for sweptContact`),x={maximumIterations:g,output:k(b.contact,[`positionAndTime`,`kineticEnergy`])}),i(a,b.status!=null,`output.status must supply the scalar status views`),te(a,b.status,Mn,e=>`output.status.${String(e)} is unsupported`);let S=k(b.status,Mn),C={...b,status:S,contact:x?.output},w=(n,r,o)=>{I(a,n,r,c),R(r,[o],`${a} ${n}`),F(`${a} ${n}`,t,[r]);let s=ee(r);return i(a,`readAsync`in s&&(s.usage&e.COPY_SRC)!==0,`${n} must be a fixed readable buffer import with COPY_SRC usage`),i(a,s.device===t.device&&s.byteLength>=r.byteOffset+4*c,`${n} must have ${c} readable rows on the graph device`),s},T=w(`elevation.storage.values`,v.values,`float32`),E=y.validity?w(`elevation.validity`,y.validity,`uint32`):void 0,D=new Set([T,E]);for(let[n,r,o,s]of[[`output.reachProbability`,C.reachProbability,`float32`,c],[`output.maximumKineticEnergy`,C.maximumKineticEnergy,`float32`,c],[`output.passageCounts`,C.passageCounts,`uint32`,c],[`output.stoppingCounts`,C.stoppingCounts,`uint32`,c],[`output.validity`,C.validity,`uint32`,c],...Mn.map(e=>[`output.status.${e}`,S[e],`uint32`,1]),...x?[[`output.contact.positionAndTime`,x.output.positionAndTime,`float32x4`,m],[`output.contact.kineticEnergy`,x.output.kineticEnergy,`float32`,m]]:[]]){I(a,n,r,s),R(r,[o],`${a} ${n}`),F(`${a} ${n}`,t,[r]),i(a,(r.buffer.usage&e.STORAGE)!==0,`${n} must have STORAGE usage`);let c=ee(r);i(a,!D.has(c),`${n} must use a distinct buffer`),D.add(c)}let O=Math.ceil(m/32),A=4*c*O;L(a,`grid cell count × releaseZones visitation bytes`,A,4,hn);let j=16*c,z=4*Nn(m,x!==void 0),B=4*(13+2*c),V=A+j+z+B+(h>0?12:0),U=r.maximumResidentBytes??268435456;return L(a,`maximumResidentBytes`,U,V+1,gn),P(t.device,a,`terrain parameters`,B,`reduce grid size`),{id:a,grid:o,cellCount:c,basis:s,settings:f,zones:p,realizationCount:m,elevation:y,source:T,maskSource:E,output:C,sweptContact:x,visitationWordsPerCell:O,scratchByteLengths:{visitation:A,cellLedger:j,trajectoryState:z},maximumIterations:h,maximumResidentBytes:U,analysisByteLength:V}}var Q=26,$=20,Zn=520,Qn=.5,$n=24,er=he({parameters:ge,caption:`Synthetic slope. Color shows the fraction of released spheres that reached each cell.`,createInputs({seed:e,world:t}){let n={width:Q,height:$,affine:[Qn,0,0,0,-.5,$*Qn],pixelInterpretation:`area`},r=Float32Array.from({length:Zn},(e,t)=>{let n=t%Q,r=Math.floor(t/Q),i=(n-25/2)*Qn,a=r*Qn,o=i-1.2*Math.sin(a*.4);return 4-.39*a+.075*o**2}),i=[0,0,t.width,t.height],a=Array.from({length:7},(e,t)=>113+t),o=Float32Array.from(a.flatMap(e=>me(Q,$,i,e%Q,Math.floor(e/Q))));return{grid:n,elevation:r,seed:e>>>0,bounds:i,releasePositions:o,cells:a}},build(e,t){return{outputs:{terrain:e.upload(`terrain`,`float32`,t.elevation),releases:e.upload(`release-cells`,`float32x2`,t.releasePositions),probe:{}}}},async afterRun({device:e,inputs:t,outputs:r,values:i,upload:a,allocate:o}){let s=new n(e,{id:`terrain-rockfall-demo`}),c=e=>fe(s,e.id,e.buffer,e.format,e.length),l=e=>c(o(e,`uint32`,1)),u=e=>c(o(e,`uint32`,Zn)),d=o(`reach-probability`,`float32`,Zn),f=o(`maximum-kinetic-energy`,`float32`,Zn),p=await Yn.create(s,{grid:t.grid,elevation:{id:`elevation`,format:`float32`,storage:{kind:`buffer`,values:c(a(`elevation`,`float32`,t.elevation))}},releaseZones:[{cells:t.cells,realizationCount:$n}],settings:{radius:.1,mass:2,releaseHeight:.25,initialVelocity:[0,-3.5,0],velocityJitter:i.velocityJitter,seed:t.seed,timeStep:.04},maximumIterations:i.maximumIterations,output:{reachProbability:c(d),maximumKineticEnergy:c(f),passageCounts:u(`passage-counts`),stoppingCounts:u(`stopping-counts`),validity:u(`validity`),status:{complete:l(`complete`),converged:l(`converged`),iterationCount:l(`iteration-count`),iterationLimitReached:l(`iteration-limit-reached`),unresolvedCount:l(`unresolved-count`),invalidCount:l(`invalid-count`),approximation:l(`approximation`)}}});try{s.add(p);let t=await s.compileAsync();try{let n=e.createCommandEncoder({id:`terrain-rockfall-demo`});try{t.encode(n,{parameters:void 0}),e.submit(n.finish())}finally{n.destroy()}let i=async e=>{let t=await e.buffer.readAsync();return new Float32Array(t.buffer,t.byteOffset,e.length)},[a,o]=await Promise.all([i(d),i(f)]);r.probe.reach=a,r.probe.energy=o}finally{t.destroy()}}finally{p.destroy()}return{reach:d}},interaction:{kind:`probe`,hint:`probe rockfall reach`,rest:[.5,.38],resolve(e,{inputs:t,outputs:n}){let{column:r,row:i,index:a}=pe(Q,$,t.bounds,e.x,e.y),o=me(Q,$,t.bounds,r,i),s=n.probe.reach?.[a],c=n.probe.energy?.[a];return{glyphs:[{shape:`crosshair`,at:o}],readout:s!==void 0&&c!==void 0?`${Math.round(100*s)}% reached · ${c.toFixed(1)} J peak`:`${t.elevation[a].toFixed(1)} m DEM`}}},draw:({outputs:e,extra:t})=>[{layer:`raster`,context:!0,values:e.terrain,columns:Q,rows:$,ramp:`grey`,range:[0,6],hillshade:.6,smoothing:!0},{layer:`dots`,context:!0,positions:e.releases,radius:2.5},...t?[{layer:`raster`,values:t.reach,columns:Q,rows:$,range:[0,.35],fade:!0}]:[]]});export{er as default};