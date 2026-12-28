// The two views use the original 7x7 filter bank, four quadrants per filter,
// eight spatial relations and seven ink-grid signals for each binary reader.
function enlarged(small){
  const big=new Float32Array(56*56);
  for(let i=0;i<56;i++)for(let j=0;j<56;j++){
    const y=Math.min(27,Math.max(0,i/2-.25)),x=Math.min(27,Math.max(0,j/2-.25));
    const a=Math.floor(y),b=Math.floor(x),c=Math.min(27,a+1),d=Math.min(27,b+1);
    const dy=y-a,dx=x-b;
    big[56*i+j]=(1-dy)*((1-dx)*small[28*a+b]+dx*small[28*a+d])
                     +dy*((1-dx)*small[28*c+b]+dx*small[28*c+d]);
  }
  return big;
}
function inkGrid(x,n){
  let l=n,t=n,r=-1,b=-1;
  for(const cutoff of [Math.fround(90/255),Number.MIN_VALUE]){
    for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(x[i*n+j]>=cutoff){
      l=Math.min(l,j);t=Math.min(t,i);r=Math.max(r,j);b=Math.max(b,i);
    }
    if(r>=0)break;
  }
  const grid=new Float64Array(49);
  if(r<0)return grid;
  for(let i=0;i<7;i++)for(let j=0;j<7;j++){
    const y0=t+Math.floor(i*(b-t+1)/7),y1=t+Math.ceil((i+1)*(b-t+1)/7);
    const x0=l+Math.floor(j*(r-l+1)/7),x1=l+Math.ceil((j+1)*(r-l+1)/7);
    let sum=0;
    for(let y=y0;y<y1;y++)for(let col=x0;col<x1;col++)sum+=x[y*n+col];
    grid[7*i+j]=sum/((y1-y0)*(x1-x0));
  }
  return grid;
}
function detector(net,x,n,grid){
  const w=net.weights,size=n-6,area=size*size;
  const map=new Float64Array(20*area),raw=new Float64Array(95).fill(-Infinity);
  const filters=w["base.filters.weight"];
  for(let k=0;k<20;k++){
    const start=22*Math.floor(k/5)+4*(k%5);
    for(let y=0;y<size;y++)for(let j=0;j<size;j++){
      let sum=w["base.filters.bias"][k];
      for(let r=0;r<7;r++)for(let c=0;c<7;c++)sum+=filters[49*k+7*r+c]*x[(y+r)*n+j+c];
      map[k*area+y*size+j]=sum;
      const q=start+(y>=size/2?2:0)+(j>=size/2?1:0);
      if(sum>raw[q])raw[q]=sum;
    }
  }
  net.rules.forEach(([a,b,dx,dy,r],i)=>{
    let best=-Infinity;
    for(let y=0;y<size;y++)for(let j=0;j<size;j++){
      const here=map[a*area+y*size+j];
      if(here<=best)continue;
      for(let row=Math.max(0,y+dy-r);row<=Math.min(size-1,y+dy+r);row++){
        for(let col=Math.max(0,j+dx-r);col<=Math.min(size-1,j+dx+r);col++){
          best=Math.max(best,Math.min(here,map[b*area+row*size+col]));
        }
      }
    }
    raw[22*Math.floor(i/2)+20+i%2]=best;
  });
  for(let i=0;i<7;i++){
    let z=w["base.grown.bias"][i];
    for(let j=0;j<49;j++)z+=grid[j]*w["base.grown.weight"][i*49+j];
    raw[88+i]=z;
  }
  function curve(prefix,i,z){
    const slope=Math.exp(w[prefix+".log_slope"][i]),mid=w[prefix+".midpoint"][i];
    return w[prefix+".lower"][i]+Math.exp(w[prefix+".log_range"][i])/(1+Math.exp(-slope*(z-mid)));
  }
  let z=w["base.head.bias"][0];
  for(let i=0;i<95;i++)z+=w["base.head.weight"][i]*curve("hidden",i,raw[i]);
  return 1/(1+Math.exp(5-10*curve("output",0,z)));
}
function detect(pixels,largeOnly=false,cached=[]){
  const x=Float32Array.from(pixels,v=>v/255);
  function score(img,n){
    const grid=inkGrid(img,n);
    return data.detectors.map(net=>detector(net,img,n,grid));
  }
  return [largeOnly?null:score(x,28),cached[1]??score(enlarged(x),56)];
}
const AMBIGUOUS=-2;
function competingDigits(votes){
  return Array.from({length:10},(_,i)=>i).filter(d=>votes.some(view=>view[d]>=data.ambiguityCutoff));
}
function voteFor(view,guess){
  let rival=guess===0?1:0;
  for(let d=0;d<view.length;d++){
    if(d!==guess&&view[d]>view[rival])rival=d;
  }
  const score=view[guess],other=view[rival];
  return {score,rival,other,yes:score>0&&score>=data.voteRatio*other};
}
function ratioConfirmed(votes,guess,best){
  return voteFor(votes[1],guess).yes&&(best>=data.highCutoff||voteFor(votes[0],guess).yes);
}
function needsSmallCheck(large,guess,best){
  return best>data.dualStroke&&large[guess]>data.dualVote&&!voteFor(large,guess).yes;
}
function choose(reading,votes,rule){
  if(reading.flat)return rule==="two_view"?AMBIGUOUS:-1;
  const {guess,best,order}=reading,top=order.slice(0,4);
  if(rule==="two_view"){
    if(best>data.directCutoff)return guess;
    if(best<data.minConfirm)return AMBIGUOUS;
    if(ratioConfirmed(votes,guess,best))return guess;
    const dual=best>data.dualStroke&&votes[0]&&votes.every(view=>view[guess]>data.dualVote);
    return dual?guess:AMBIGUOUS;
  }
  if(rule==="cascade"&&best>=data.cutoff)return guess;
  if((rule==="agreement"||rule==="cascade")&&competingDigits(votes).length>=2)return AMBIGUOUS;
  if(rule==="agreement"){
    const confirmed=best>=data.cutoff&&votes.every(view=>
      view[guess]>=data.cutoff&&view.every((score,d)=>d===guess||score<.5));
    return confirmed?guess:-1;
  }
  if(best>=.999)return guess;
  if(rule==="original")return -1;
  const threshold=rule==="cascade"?data.cutoff:.5;
  const sole=votes.map(v=>top.filter(d=>v[d]>=threshold));
  if(sole.some(s=>s.length!==1)||sole[0][0]!==sole[1][0])return -1;
  if(rule==="cascade"||rule==="override")return sole[0][0];
  if(sole[0][0]!==guess||best<.95)return -1;
  if(rule==="strict"&&(best<.995||votes.some(v=>v[guess]<.75||top.slice(1).some(d=>v[d]>.25))))return -1;
  return guess;
}
function checkDigit(reading,votes,decision,d,mode=data.mode){
  if(decision===AMBIGUOUS)return "Ambiguous";
  if(decision>=0)return d===decision?"Yes":"No";
  if(mode==="two_view"||mode==="cascade"||mode==="agreement")return "Unknown";
  if(!reading.order.slice(0,4).includes(d)&&reading.scores[d]<.001&&votes.every(v=>v[d]<=.25))return "No";
  return "Unknown";
}
