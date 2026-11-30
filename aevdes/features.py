"""Feature extraction primitives used by the historical AV pipeline.

No participant recordings or external checkpoints are distributed.
"""
import hashlib
import json
import math
import subprocess
import numpy as np

FPS, W, H = 4, 640, 384
GEOM = ('center_x', 'center_y', 'log_eye_scale', 'eye_roll', 'nose_x', 'nose_y', 'mouth_x', 'mouth_y', 'mouth_width', 'mouth_slope')
GDIM = 30
MODEL = 'audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim'
REV = '6eba34a2485ea31cb03600241787c3a5edab8626'


def pooling(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():raise RuntimeError('Invalid time features')
    return np.concatenate((x.mean(0),x.std(0))).astype(np.float32)


def audio_decode(exe,path,start):
    cmd=[exe,'-nostdin','-hide_banner','-loglevel','error','-ss',f'{start:.4f}','-i',str(path),'-t','3.6000','-vn','-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-acodec','pcm_f32le','pipe:1']
    x=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=150,check=True)
    y=np.frombuffer(x.stdout,dtype='<f4').copy()[:57600]
    if len(y)<16000//3 or not np.isfinite(y).all():raise RuntimeError(f'Bad audio {path} start={start}')
    # No synthetic padding in XLS-R: pool only frames from decoded audio.
    return y


def geometry(face):
    x,y,w,h=map(float,face[:4]);p=np.asarray(face[4:14],dtype=np.float64).reshape(5,2)
    eyes=p[:2][np.argsort(p[:2,0])];mouth=p[3:][np.argsort(p[3:,0])];d=eyes[1]-eyes[0];s=np.linalg.norm(d)
    if not np.isfinite(p).all() or s<4 or min(w,h)<10:return None
    u=d/s;v=np.array([-u[1],u[0]]);mid=eyes.mean(0)
    def norm(q):return np.array([(q-mid)@u,(q-mid)@v])/s
    n=norm(p[2]);m=norm(mouth.mean(0));md=mouth[1]-mouth[0]
    return np.array([(x+w/2)/W,(y+h/2)/H,np.log(s/W),np.arctan2(d[1],d[0]),*n,*m,np.linalg.norm(md)/s,md@v/s])


def describe(h,g,mask):
    valid=mask & np.isfinite(h).all(1) & np.isfinite(g).all(1)
    n=int(valid.sum());pairs=valid[1:]&valid[:-1]
    static=pooling(h[valid]) if n>=4 else np.full(2048,np.nan,dtype=np.float32)
    if n>=4:
        a=g[valid];delta=np.abs(np.diff(g,axis=0)[pairs]).mean(0)*FPS if pairs.sum()>=2 else np.full(len(GEOM),np.nan)
        geom=np.concatenate([a.mean(0),a.std(0),delta]).astype(np.float32)
    else:geom=np.full(GDIM,np.nan,dtype=np.float32)
    return static,geom,[int(mask.sum()),n,int(pairs.sum())]


def decode(exe,path):
    # FFmpeg handles Windows Unicode paths; constant sampling grid, padded aspect ratio.
    vf=f'fps={FPS}:start_time=0,scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2'
    cmd=[exe,'-nostdin','-hide_banner','-loglevel','error','-i',str(path),'-map','0:v:0','-an','-sn','-vf',vf,'-pix_fmt','bgr24','-f','rawvideo','pipe:1']
    r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=300)
    if r.stderr.strip():raise RuntimeError('FFmpeg reported decoding errors: '+r.stderr.decode(errors='replace')[:500])
    size=W*H*3
    if not r.stdout or len(r.stdout)%size:raise RuntimeError('Incomplete video decode: '+str(path))
    return np.frombuffer(r.stdout,dtype=np.uint8).reshape(-1,H,W,3)


def load_model(device):
    import torch
    from torch import nn
    from transformers import Wav2Vec2FeatureExtractor,Wav2Vec2Model,Wav2Vec2PreTrainedModel
    # The official model card uses a custom dense-tanh-out_proj regression head,
    # not the standard Wav2Vec2ForSequenceClassification projection.
    class Head(nn.Module):
        def __init__(self,c):
            super().__init__();self.dense=nn.Linear(c.hidden_size,c.hidden_size);self.dropout=nn.Dropout(c.final_dropout);self.out_proj=nn.Linear(c.hidden_size,c.num_labels)
        def forward(self,x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))
    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self,c):
            super().__init__(c);self.wav2vec2=Wav2Vec2Model(c);self.classifier=Head(c);self.post_init()
        def forward(self,input_values):
            h=self.wav2vec2(input_values=input_values,return_dict=True).last_hidden_state
            return h,self.classifier(h.mean(1))
    print(f'[LOAD] {MODEL}@{REV}; frozen, local inference, safetensors only',flush=True)
    proc=Wav2Vec2FeatureExtractor.from_pretrained(MODEL,revision=REV)
    model,info=EmotionModel.from_pretrained(MODEL,revision=REV,use_safetensors=True,output_loading_info=True)
    # Fail closed for every missing trained parameter, including regression head.
    if any(info.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')):raise RuntimeError('Checkpoint load mismatch: '+str(info))
    c=model.config
    if c.hidden_size!=1024 or c.num_hidden_layers!=12 or c.num_labels!=3 or [str(c.id2label[i]).lower() for i in range(3)]!=['arousal','dominance','valence'] or proc.sampling_rate!=16000:raise RuntimeError('Unexpected model config')
    return proc,model.requires_grad_(False).eval().to(device=device,dtype=torch.float32)


def aggregate(hs,adv):
    if not hs or len(hs)!=len(adv):raise RuntimeError('Invalid windows')
    a=np.asarray(adv,dtype=np.float64)
    if a.shape!=(len(hs),3) or not np.isfinite(a).all():raise RuntimeError('Invalid ADV values')
    if any(h.ndim!=2 or h.shape[1]!=1024 for h in hs):raise RuntimeError('Unexpected encoder shape')
    return dict(embedding=np.mean([pooling(h) for h in hs],axis=0),adv=np.concatenate([a.mean(0),a.std(0)]))


def starts_for_duration(overlap):
    # Same original v42/v44 3.6 s, up to 3 evenly spaced windows.
    if overlap<=3.6+.02:return [0.0]
    return list(dict.fromkeys(round(i*(overlap-3.6)/2,4) for i in range(3)))
