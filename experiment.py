"""Silent embodied J-space experiment. Run --smoke before downloading models."""
import argparse, json, math
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw

def unit(x):
    return torch.nn.functional.normalize(x.float(),dim=-1)

class Room:
    def __init__(self):
        self.reset()
    def reset(self):
        self.x=self.z=self.yaw=0.
    def frame(self):
        im=Image.new("RGB",(224,224),(115,155,190))
        d=ImageDraw.Draw(im); d.rectangle((0,112,224,224),fill=(110,100,85))
        objects=[]
        for i in range(-5,6):
            for j in range(1,8):
                x,z=i*1.7-self.x,j*2.-self.z
                c,s=math.cos(self.yaw),math.sin(self.yaw)
                X,Z=c*x-s*z,s*x+c*z
                if Z>.3:
                    objects.append((Z,X,i,j))
        for Z,X,i,j in sorted(objects,reverse=True):
            u=112+105*X/Z; r=min(180,45/Z); v=112+65/Z
            if -r<u<224+r:
                d.rectangle((u-r,v-2*r,u+r,v),fill=((i*43+160)%256,(j*51+70)%256,90),outline=(30,30,30))
        return np.asarray(im).copy()
    def clip(self,a):
        frames=[]
        for _ in range(16):
            self.yaw+=float(a[1])*.035
            self.x+=math.sin(self.yaw)*float(a[0])*.035
            self.z+=math.cos(self.yaw)*float(a[0])*.035
            frames.append(self.frame())
        return frames

class Video:
    def __init__(self,device,model_id):
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
        self.device=device
        self.proc=VideoMAEImageProcessor.from_pretrained(model_id)
        self.model=VideoMAEForVideoClassification.from_pretrained(model_id).to(device).eval()
        self.model.requires_grad_(False)
        self.labels=self.model.config.id2label
        self.layer=round(self.model.config.num_hidden_layers*.87)
    def encode(self,frames,grad=False):
        x=self.proc(list(frames),return_tensors="pt").pixel_values.to(self.device)
        if not grad:
            with torch.no_grad():
                return self.model(x,output_hidden_states=True).hidden_states[self.layer].mean(1)[0].float()
        block=self.model.videomae.encoder.layer[self.layer-1]
        delta=torch.zeros(self.model.config.hidden_size,device=self.device,requires_grad=True)
        def hook(m,args,out):
            return (out[0]+delta,)+out[1:] if isinstance(out,tuple) else out+delta
        handle=block.register_forward_hook(hook)
        try:
            logits=self.model(x).logits[0]
            return logits,delta
        finally:
            handle.remove()

def fit(q,v):
    # Thin SVD: fit only supported anchor subspaces, never arbitrary null-space rotation.
    q=unit(q); v=unit(v)
    qm,vm=q.mean(0),v.mean(0)
    U,S,Vh=torch.linalg.svd((q-qm).T@(v-vm),full_matrices=False)
    k=min(len(q)-1,int((S>S[0]*1e-5).sum()))
    return U[:,:k]@Vh[:k],k

def motor_train(video,room,n,device):
    views=[]; goals=[]; acts=[]
    for i in range(n):
        room.reset()
        room.yaw=float(np.random.uniform(-.6,.6))
        room.x=float(np.random.uniform(-1,1))
        a=np.random.uniform(-1,1,2).astype("float32")
        view=video.encode([room.frame()]*16)
        goal=video.encode(room.clip(a))-view
        views.append(view); goals.append(goal); acts.append(a)
        if i%20==0: print("babble",i,n,flush=True)
    X=torch.stack(views); G=torch.stack(goals); A=torch.tensor(np.array(acts),device=device)
    scale=G.norm(dim=1).median().clamp_min(1e-6)
    net=nn.Sequential(nn.Linear(X.shape[1]*2,128),nn.ReLU(),nn.Linear(128,2),nn.Tanh()).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    cut=max(1,int(n*.8))
    for _ in range(250):
        pred=net(torch.cat([unit(X[:cut]),G[:cut]/scale],1))
        loss=(pred-A[:cut]).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred=net(torch.cat([unit(X[cut:]),G[cut:]/scale],1))
        print("held-out inverse MSE",float((pred-A[cut:]).square().mean()),"zero baseline",float(A[cut:].square().mean()))
    return net,scale

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--samples",type=int,default=120)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--video",default="MCG-NJU/videomae-base-finetuned-kinetics")
    p.add_argument("--pack",default="")
    p.add_argument("--steps",type=int,default=12)
    a=p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    room=Room()
    if a.smoke:
        q=torch.randn(20,32); v=q@torch.randn(32,16)
        R,k=fit(q,v); assert R.shape==(32,16) and k<=19
        assert np.any(room.frame()!=room.clip([1,.5])[-1])
        print("room and alignment smoke passed (no neural evidence)"); return
    from buddy.brain import load
    from buddy.qwen import resid_module,out_tensor,replace_out
    dev=a.device
    video=Video(dev,a.video)
    net,scale=motor_train(video,room,max(10,a.samples),dev)
    brain=load(a.pack,dev,"bfloat16" if dev=="cuda" else "float32")
    pairs=[(int(i),str(w).lower()) for i,w in video.labels.items() if str(w).lower() in brain.reader.index]
    if len(pairs)<12: raise RuntimeError("Too few exact single-word anchors: "+str(pairs))
    print("anchors",pairs)
    # Average common-patch gradients over several clips; class names only match anchors.
    rows=[]
    for _ in range(4):
        room.reset()
        logits,delta=video.encode(room.clip(np.random.uniform(-1,1,2)),grad=True)
        rows.append(torch.stack([torch.autograd.grad(logits[i],delta,retain_graph=True)[0] for i,w in pairs]))
    V=torch.stack(rows).mean(0)
    Q=torch.stack([brain.reader.V[brain.reader.index[w]].float() for i,w in pairs])
    perm=torch.randperm(len(pairs),device=dev); cut=int(.8*len(pairs)); tr,te=perm[:cut],perm[cut:]
    R,k=fit(Q[tr],V[tr]); S,_=fit(Q[tr],V[tr[torch.randperm(len(tr),device=dev)]])
    print("rank",k,"held-out direction cosine real/shuffled",float((unit(Q[te]@R)*unit(V[te])).sum(1).mean()),float((unit(Q[te]@S)*unit(V[te])).sum(1).mean()))
    records=[]
    def act(goal,view):
        with torch.no_grad(): return net(torch.cat([unit(view),goal],0)).cpu().numpy()
    for i in te.tolist():
        for name,M in [("real",R),("shuffled",S),("zero",None)]:
            room.reset(); view=video.encode([room.frame()]*16)
            goal=unit(Q[i]@M) if M is not None else torch.zeros_like(view)
            command=act(goal,view); frames=room.clip(command)
            achieved=video.encode(frames)-view
            records.append(dict(word=pairs[i][1],condition=name,action=command.tolist(),pose=[room.x,room.z,room.yaw],target_cos=float(unit(achieved)@unit(V[i]))))
    # Silent closed loop: fixed neutral token carrier, no generated tokens or action words.
    for name,M in [("real",R),("shuffled",S),("zero",None)]:
        room.reset(); frames=room.clip([0,0]); previous=video.encode(frames)
        ids=brain.tok("...",return_tensors="pt").input_ids.to(dev)
        for t in range(a.steps):
            view=video.encode(frames); change=view-previous
            push=unit(change@M.T@brain.R)*float(brain.hbar)*.15 if M is not None else torch.zeros_like(brain.mu)
            def inject(m,args,o):
                return replace_out(o,out_tensor(o)+push.to(out_tensor(o).dtype))
            h=resid_module(brain.model,brain.l_steer).register_forward_hook(inject)
            try:
                with torch.no_grad():
                    out=brain.model.model(input_ids=ids,output_hidden_states=True,use_cache=False)
                    gist=out.hidden_states[brain.l_read][0,-1].float()-brain.mu
            finally: h.remove()
            goal=unit(gist@M) if M is not None else torch.zeros_like(view)
            command=act(goal,view); previous=view; frames=room.clip(command)
            records.append(dict(condition=name,step=t,action=command.tolist(),pose=[room.x,room.z,room.yaw]))
        Image.fromarray(frames[-1]).save("room_"+name+".png")
    with open("results.json","w") as f: json.dump(dict(anchors=pairs,rank=k,records=records),f,indent=2)
    print("Saved results.json and room images")
if __name__=="__main__": main()
