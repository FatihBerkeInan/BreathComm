/* Independent deterministic regressors for the network-free JS runtime.
 * No network, subprocess, native ML backend, word labels or time features.
 */
function random(seed){let s=seed|0;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296;};}
function decode64(text,type='f32'){
 const alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/',lookup={};for(let i=0;i<64;i++)lookup[alphabet[i]]=i;
 const bytes=new Uint8Array(Math.floor(text.length*3/4)-(text.endsWith('==')?2:text.endsWith('=')?1:0));let acc=0,bits=0,pos=0;
 for(const ch of text){if(ch==='=')break;acc=(acc<<6)|lookup[ch];bits+=6;if(bits>=8){bits-=8;bytes[pos++]=(acc>>bits)&255;}}
 const view=new DataView(bytes.buffer),size=type==='f64'?8:4,output=new Float64Array(bytes.length/size);
 for(let i=0;i<output.length;i++)output[i]=type==='f64'?view.getFloat64(i*8,true):view.getFloat32(i*4,true);return output;
}
function unpack(r){return {...r,x:decode64(r.x),y:decode64(r.y,'f64'),t:decode64(r.t,'f64'),old_baseline:r.old_baseline?decode64(r.old_baseline,'f64'):null};}
function combine(rows){const p=rows[0].p,n=rows.reduce((s,r)=>s+r.n,0),x=new Float64Array(n*p),y=new Float64Array(n);let off=0;for(const r of rows){x.set(r.x,off*p);y.set(r.y,off);off+=r.n;}return{p,n,x,y};}
function solve(A,b){const n=b.length,a=A.map((r,i)=>[...r,b[i]]);for(let k=0;k<n;k++){let pivot=k;for(let i=k+1;i<n;i++)if(Math.abs(a[i][k])>Math.abs(a[pivot][k]))pivot=i;[a[k],a[pivot]]=[a[pivot],a[k]];const v=a[k][k]||1e-12;for(let j=k;j<=n;j++)a[k][j]/=v;for(let i=0;i<n;i++)if(i!==k){const f=a[i][k];for(let j=k;j<=n;j++)a[i][j]-=f*a[k][j];}}return a.map(r=>r[n]);}
function fitRidge(data,alpha,p=40){
 const mean=new Float64Array(p),sd=new Float64Array(p);let yMean=0;for(let i=0;i<data.n;i++){yMean+=data.y[i]/data.n;for(let j=0;j<p;j++)mean[j]+=data.x[i*data.p+j]/data.n;}
 for(let i=0;i<data.n;i++)for(let j=0;j<p;j++)sd[j]+=(data.x[i*data.p+j]-mean[j])**2/data.n;for(let j=0;j<p;j++)sd[j]=Math.sqrt(sd[j])||1;
 const A=Array.from({length:p},()=>new Float64Array(p)),b=new Float64Array(p),z=new Float64Array(p);
 for(let i=0;i<data.n;i++){for(let j=0;j<p;j++)z[j]=(data.x[i*data.p+j]-mean[j])/sd[j];const y=data.y[i]-yMean;for(let j=0;j<p;j++){b[j]+=z[j]*y;for(let k=0;k<=j;k++)A[j][k]+=z[j]*z[k];}}
 for(let j=0;j<p;j++){A[j][j]+=alpha;for(let k=0;k<j;k++)A[k][j]=A[j][k];}return{kind:'ridge',p,mean:Array.from(mean),sd:Array.from(sd),coef:solve(A,b),intercept:yMean};
}
function predictRidge(model,data){const out=new Float64Array(data.n);for(let i=0;i<data.n;i++){let s=model.intercept;for(let j=0;j<model.p;j++)s+=model.coef[j]*(data.x[i*data.p+j]-model.mean[j])/model.sd[j];out[i]=Math.max(0,s);}return out;}
function fitBoost(data,config){
 const p=config.p||data.p,binCount=16,rng=random(6801),thresholds=[];const rows=Array.from({length:data.n},(_,i)=>i);
 for(let j=0;j<p;j++){const sorted=rows.map(i=>data.x[i*data.p+j]).sort((a,b)=>a-b);thresholds.push(Array.from({length:binCount-1},(_,k)=>sorted[Math.floor((k+1)*sorted.length/binCount)]));}
 const bins=new Uint8Array(data.n*p);for(let i=0;i<data.n;i++)for(let j=0;j<p;j++){const v=data.x[i*data.p+j],ts=thresholds[j];let b=0;while(b<ts.length&&v>ts[b])b++;bins[i*p+j]=b;}
 let intercept=0;for(const y of data.y)intercept+=y/data.n;const predictions=new Float64Array(data.n);predictions.fill(intercept);const residual=new Float64Array(data.n),trees=[];
 const lambda=config.lambda||20,leaf=config.leaf||30,rate=config.rate||.06;
 function build(indices,depth){let total=0;for(const i of indices)total+=residual[i];const node={value:total/(indices.length+lambda)};if(depth>=config.depth||indices.length<2*leaf)return node;let best=total*total/(indices.length+lambda),feature=-1,boundary=-1;
  for(let j=0;j<p;j++){if(rng()>.75)continue;const counts=new Int32Array(binCount),sums=new Float64Array(binCount);for(const i of indices){const b=bins[i*p+j];counts[b]++;sums[b]+=residual[i];}let leftN=0,leftSum=0;
   for(let b=0;b<binCount-1;b++){leftN+=counts[b];leftSum+=sums[b];const rightN=indices.length-leftN;if(leftN<leaf||rightN<leaf)continue;const gain=leftSum*leftSum/(leftN+lambda)+(total-leftSum)**2/(rightN+lambda);if(gain>best+1e-8){best=gain;feature=j;boundary=b;}}
  }
  if(feature<0)return node;const left=[],right=[];for(const i of indices)(bins[i*p+feature]<=boundary?left:right).push(i);node.feature=feature;node.threshold=thresholds[feature][boundary];node.boundary=boundary;node.left=build(left,depth+1);node.right=build(right,depth+1);return node;
 }
 for(let iteration=0;iteration<config.iterations;iteration++){
  for(let i=0;i<data.n;i++)residual[i]=data.y[i]-predictions[i];const selected=rows.filter(()=>rng()<.8);const tree=build(selected,0);trees.push(tree);
  for(let i=0;i<data.n;i++){let node=tree;while(node.feature!==undefined)node=bins[i*p+node.feature]<=node.boundary?node.left:node.right;predictions[i]+=rate*node.value;}
 }
 return{kind:'boost',p,intercept,rate,trees,config};
}
function predictBoost(model,data){const out=new Float64Array(data.n);for(let i=0;i<data.n;i++){let value=model.intercept;for(const tree of model.trees){let node=tree;while(node.feature!==undefined)node=data.x[i*data.p+node.feature]<=node.threshold?node.left:node.right;value+=model.rate*node.value;}out[i]=Math.max(0,value);}return out;}
const CANDIDATES={ridge100:{kind:'ridge',alpha:100,p:40},ridge10000:{kind:'ridge',alpha:10000,p:40},boost_original_features:{depth:3,iterations:180,p:40},boost_rich:{depth:3,iterations:180},boost_rich_deep:{depth:4,iterations:220,lambda:40},boost_rich_smooth:{depth:2,iterations:240,lambda:40}};
function fit(data,name){const c=CANDIDATES[name];return c.kind==='ridge'?fitRidge(data,c.alpha,c.p):fitBoost(data,c);}
function predict(model,data){return model.kind==='ridge'?predictRidge(model,data):predictBoost(model,data);}
function mse(y,p){let s=0;for(let i=0;i<y.length;i++)s+=(y[i]-p[i])**2;return s/y.length;}
function metrics(y,p){let ym=0,pm=0;for(let i=0;i<y.length;i++){ym+=y[i]/y.length;pm+=p[i]/y.length;}let yy=0,pp=0,yp=0;for(let i=0;i<y.length;i++){yy+=(y[i]-ym)**2;pp+=(p[i]-pm)**2;yp+=(y[i]-ym)*(p[i]-pm);}return{n:y.length,r:yp/Math.sqrt(yy*pp||1),r2:1-mse(y,p)*y.length/(yy||1),rmse_adc:Math.sqrt(mse(y,p))};}
return{unpack,combine,fit,predict,metrics,mse,CANDIDATES,fitRidge,fitBoost};
