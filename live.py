"""Live local embodied explorer. See LIVE.md."""
import argparse, base64, io, json, math, random, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
from buddy.brain import load
from buddy.qwen import resid_module, out_tensor, replace_out

def unit(x): return torch.nn.functional.normalize(x.float(),dim=-1)
A=torch.tensor([[0,0],[1,0],[-1,0],[0,1],[0,-1],[.7,.7],[.7,-.7]])
NAMES=["wait","forward","back","right","left","forward right","forward left"]

class Room:
    def __init__(self,photos):
        self.photos=photos
        self.objects=[(3.4*math.sin(i*2*math.pi/len(photos)),3.4*math.cos(i*2*math.pi/len(photos)),p) for i,p in enumerate(photos)]
        self.pose=np.zeros(3)
    def move(self,a):
        x,z,y=self.pose; y+=float(a[1])*.24
        x+=math.sin(y)*float(a[0])*.28; z+=math.cos(y)*float(a[0])*.28
        self.pose=np.array([np.clip(x,-2.8,2.8),np.clip(z,-2.8,2.8),y])
    def frame(self):
        im=Image.new("RGB",(224,224),(125,155,175)); d=ImageDraw.Draw(im)
        d.rectangle((0,112,224,224),fill=(115,105,90))
        x,z,y=self.pose; c,s=math.cos(y),math.sin(y)
        visible=[]
        for X,Z,p in self.objects:
            X,Z=X-x,Z-z; u,v=c*X-s*Z,s*X+c*Z
            if v>.25: visible.append((v,u,p))
        for v,u,p in sorted(visible,key=lambda t:-t[0]):
            size=min(300,int(130/v)); left=int(112+115*u/v-size/2); top=112-size//2
            if left<224 and left+size>0: im.paste(p.resize((size,size)),(left,top))
        return im

class Eye:
    def __init__(self,dev):
        from transformers import AutoImageProcessor, ViTForImageClassification
        name="facebook/deit-small-patch16-224"
        self.proc=AutoImageProcessor.from_pretrained(name)
        self.model=ViTForImageClassification.from_pretrained(name,attn_implementation="eager").to(dev).eval().requires_grad_(False)
        self.dev=dev; self.layer=9
    @torch.no_grad()
    def state(self,im):
        x=self.proc(images=im,return_tensors="pt").pixel_values.to(self.dev)
        h=self.model.vit.embeddings(x)
        for b in self.model.vit.encoder.layer[:self.layer]:
            h=b(h); h=h[0] if isinstance(h,tuple) else h
        return h
    def encode(self,im): return self.state(im)[:,1:].mean(1)[0].float()
    def grads(self,im,ids):
        h=self.state(im); delta=torch.zeros(h.shape[-1],device=self.dev,requires_grad=True)
        z=torch.cat([h[:,:1],h[:,1:]+delta],1)
        for b in self.model.vit.encoder.layer[self.layer:]:
            z=b(z); z=z[0] if isinstance(z,tuple) else z
        scores=self.model.classifier(self.model.vit.layernorm(z)[:,0])[0,ids]
        rows=[]
        for batch in scores.split(8):
            rows.append(torch.autograd.grad(batch,delta,torch.eye(len(batch),device=self.dev),is_grads_batched=True,retain_graph=True)[0])
        return torch.cat(rows).detach()

def fit(q,v):
    q,v=unit(q),unit(v); q=q-q.mean(0); v=v-v.mean(0)
    u,s,w=torch.linalg.svd(q.T@v,full_matrices=False)
    k=int((s>s.max()*1e-5).sum()); return u[:,:k]@w[:k]

def jpg(im):
    b=io.BytesIO(); im.save(b,format="JPEG"); return base64.b64encode(b.getvalue()).decode()

def main():
    p=argparse.ArgumentParser(); p.add_argument("--photos",default="photos"); p.add_argument("--samples",type=int,default=240); p.add_argument("--port",type=int,default=7861); p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--pack",default=""); p.add_argument("--seed",type=int,default=0); a=p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    paths=[x for x in sorted(Path(a.photos).glob("*")) if x.suffix.lower() in (".jpg",".jpeg",".png",".webp")]
    if len(paths)<4: raise SystemExit("Put at least four real object photos in photos/ (jpg/png).")
    photos=[Image.open(x).convert("RGB").resize((224,224)) for x in paths]
    room=Room(photos); eye=Eye(a.device)
    X=[]; Y=[]; U=[]
    for i in range(max(20,a.samples)):
        room.pose=np.array([*np.random.uniform(-2,2,2),np.random.uniform(-math.pi,math.pi)])
        v=eye.encode(room.frame()); j=random.randrange(len(A)); room.move(A[j]); w=eye.encode(room.frame())
        X.append(v); Y.append(w-v); U.append(A[j])
        if i%30==0: print("babbling",i,flush=True)
    X,Y,U=torch.stack(X),torch.stack(Y),torch.stack(U).to(a.device)
    center=X.mean(0); scale=(X-center).square().mean().sqrt().clamp_min(.001)
    net=nn.Sequential(nn.Linear(X.shape[1]+2,192),nn.GELU(),nn.Linear(192,X.shape[1])).to(a.device)
    def pred(x,u): return net(torch.cat([(x-center)/scale,u],-1))*scale
    cut=int(len(X)*.8); opt=torch.optim.Adam(net.parameters(),lr=.002)
    for i in range(400):
        ix=torch.randint(cut,(64,),device=a.device); loss=(pred(X[ix],U[ix])-Y[ix]).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): mse=float((pred(X[cut:],U[cut:])-Y[cut:]).square().mean()); zero=float(Y[cut:].square().mean())
    print("forward MSE",mse,"zero",zero)
    brain=load(a.pack,a.device,"bfloat16" if a.device=="cuda" else "float32")
    pairs={}
    for i,label in eye.model.config.id2label.items():
        for w in label.lower().split(","):
            w=w.strip()
            if w.isalpha() and w in brain.reader.index and w not in pairs: pairs[w]=int(i); break
    words=list(pairs); ids=list(pairs.values())
    if len(words)<20: raise RuntimeError("Too few anchors")
    V=torch.stack([eye.grads(im,ids) for im in photos[:8]]).mean(0)
    Q=torch.stack([brain.reader.V[brain.reader.index[w]].float() for w in words])
    ix=torch.randperm(len(words),device=a.device); cut=int(.8*len(words)); tr,te=ix[:cut],ix[cut:]
    R=fit(Q[tr],V[tr]); S=fit(Q[tr],V[tr[torch.randperm(len(tr),device=a.device)]])
    qm=unit(Q[tr]).mean(0); vm=unit(V[tr]).mean(0)
    def score(M): return float((unit((unit(Q[te])-qm)@M)*unit(unit(V[te])-vm)).sum(1).mean())
    metrics=dict(forward_mse=mse,zero_mse=zero,anchors=len(words),heldout_real=score(R),heldout_shuffled=score(S))
    print(metrics,flush=True)
    lock=threading.Lock(); state=dict(mode="real",fatigue=.4,paused=False,nudge="",frame="",thought="",seeing=[],trail=[],metrics=metrics,step=0,action="wait",error=0,objects=[[x,z] for x,z,_ in room.objects])
    page=Path(__file__).with_name("live.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=="/": data=page; typ="text/html"
            elif self.path=="/state":
                with lock: data=json.dumps(state).encode()
                typ="application/json"
            else: self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type",typ); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if self.path!="/control": self.send_error(404); return
            try:
                n=int(self.headers.get("Content-Length",0))
                if not 0<n<=4096: raise ValueError()
                d=json.loads(self.rfile.read(n))
                with lock:
                    if d.get("mode") in ("real","shuffled","blind","zero"): state["mode"]=d["mode"]
                    if "fatigue" in d: state["fatigue"]=max(0,min(2,float(d["fatigue"])))
                    if "paused" in d: state["paused"]=bool(d["paused"])
                    if "nudge" in d: state["nudge"]=str(d["nudge"])[:300]
                self.send_response(204); self.end_headers()
            except Exception: self.send_error(400)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(("127.0.0.1",a.port),Handler); threading.Thread(target=server.serve_forever,daemon=True).start()
    print("Open http://127.0.0.1:"+str(a.port),flush=True)
    room.pose=np.zeros(3); fatigue=torch.zeros_like(center); goal=torch.zeros_like(center); previous_mode=None; last=0; expected=None; trail=[]
    carrier="I am here. I wonder what comes next."
    def think(v,M,blind,nudge):
        ids=brain.tok(carrier+(" "+nudge if nudge else ""),return_tensors="pt").input_ids.to(a.device)
        # Compare with identical text carrier without vision; only the first slot receives the push.
        push=unit((v-center)@M.T@brain.R)*float(brain.hbar)*.15
        if blind: push.zero_()
        def hook(m,args,o):
            h=out_tensor(o).clone(); h[:,0]+=push.to(h.dtype); return replace_out(o,h)
        with torch.no_grad():
            base=brain.model.model(input_ids=ids,output_hidden_states=True,use_cache=False).hidden_states[brain.l_read][0,-1].float()
            handle=resid_module(brain.model,brain.l_steer).register_forward_hook(hook)
            try:
                h=brain.model.model(input_ids=ids,output_hidden_states=True,use_cache=False).hidden_states[brain.l_read][0,-1].float()
                out=brain.model.generate(ids,max_new_tokens=28,do_sample=False,pad_token_id=brain.tok.eos_token_id,use_cache=False)
            finally: handle.remove()
        # Separate sensory contribution from text-only nudge. Blind retains outgoing text goal.
        gist=h-brain.mu
        g=(unit(gist)-qm)@M
        seeing=brain.reader.frame(h[None,:],K=6)[2]
        return unit(g),brain.tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True),seeing,float((h-base).norm())
    try:
        while True:
            with lock: mode=state["mode"]; paused=state["paused"]; strength=state["fatigue"]; nudge=state["nudge"]
            if paused: time.sleep(.15); continue
            im=room.frame(); v=eye.encode(im); error=0 if expected is None else float((v-expected).norm())
            if mode!=previous_mode: goal.zero_(); fatigue.zero_(); last=0; previous_mode=mode
            if time.monotonic()-last>4:
                M=S if mode=="shuffled" else R
                goal,thought,seeing,effect=think(v,M,mode in ("blind","zero"),nudge)
                if mode=="zero": goal.zero_()
                with lock: state.update(thought=thought,seeing=seeing,sensory_effect=effect,thought_frame=jpg(im))
                last=time.monotonic()
            with torch.no_grad():
                candidates=pred(v.expand(len(A),-1),A.to(a.device)); candidates[0].zero_()
                fatigue=.95*fatigue+.05*unit(v-center)
                target=goal-strength*fatigue if mode!="zero" else torch.zeros_like(goal)
                scores=unit(candidates)@target; j=int(scores.argmax())
                expected=v+candidates[j]
            room.move(A[j]); trail.append(room.pose.tolist()); trail=trail[-300:]
            with lock:
                state.update(frame=jpg(room.frame()),trail=trail,action=NAMES[j],error=error,scores=scores.tolist(),step=state["step"]+1)
                record={k:state[k] for k in ("mode","step","action","error","scores","sensory_effect","thought","seeing")}
                record["pose"]=room.pose.tolist()
            with open("live_log.jsonl","a",encoding="utf8") as f: f.write(json.dumps(record)+"\n")
            time.sleep(.18)
    except KeyboardInterrupt: pass
    finally: server.shutdown(); server.server_close()
if __name__=="__main__": main()
