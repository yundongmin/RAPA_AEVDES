"""Optional local media extraction with the original EfficientFace validity gate.

Requires the upstream model source and checkpoint supplied by the researcher.
The feature-only workflow does not require these dependencies.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
from .data import read_manifest, sha256
from .features import FPS, W, H, GEOM, audio_decode, decode, describe, geometry, load_model, starts_for_duration

EXPECTED_SHA = 'c2add67e34ed0811665d75c08b299d2b39f6553f97e9adf1c198bce06182c8c1'
SPATIAL = ('conv1', 'maxpool', 'stage2', 'stage3', 'stage4', 'local', 'modulator', 'conv5')


def media_path(root, value):
    p = (root / value.replace('\\', '/')).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f'Media must exist under the supplied root: {value}')
    return p


def duration(exe, path):
    r = subprocess.run([exe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(path)],
                       capture_output=True, check=True, timeout=60)
    d = float(json.loads(r.stdout)['format']['duration'])
    if not math.isfinite(d) or not .3 < d < 3600:
        raise ValueError('Invalid duration')
    return d


def load_visual(repo, checkpoint, device):
    import torch
    if sha256(checkpoint) != EXPECTED_SHA:
        raise ValueError('Unexpected EfficientFace checkpoint SHA-256')
    if not (repo / 'models/multimodalcnn.py').is_file():
        raise ValueError('Supply the upstream IA1 repository')
    sys.path.insert(0, str(repo.resolve()))
    from models.multimodalcnn import MultiModalCNN
    model = MultiModalCNN(num_classes=3, fusion='ia', seq_length=15, pretr_ef=None, num_heads=1)
    visual = model.visual_model
    source = {k.removeprefix('module.'): v for k, v in torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'].items()}
    target = visual.state_dict()
    matched = {k: v for k, v in source.items() if k in target and target[k].shape == v.shape}
    required = {k for k in target if k.split('.')[0] in SPATIAL and not k.endswith('num_batches_tracked')}
    if len(matched) < 400 or not required or required - set(matched):
        raise ValueError('Incomplete pretrained spatial backbone')
    visual.load_state_dict(matched, strict=False)
    return visual.requires_grad_(False).eval().to(device)


def video_features(exe, path, starts, detector, visual, device):
    import cv2
    import torch
    frames = decode(exe, path)
    n = len(frames)
    g = np.full((n, len(GEOM)), np.nan)
    h = np.full((n, 1024), np.nan, dtype=np.float32)
    crops, indices = [], []
    for i, im in enumerate(frames):
        _, faces = detector.detect(im)
        if faces is None or not len(faces):
            continue
        f = faces[np.argsort(-(faces[:, 2] * faces[:, 3]))]
        q = f[0]
        if len(f) > 1 and f[1, 2]*f[1, 3] >= .65*q[2]*q[3]:
            continue
        z = geometry(q)
        if z is None:
            continue
        x, y, w, hh = map(float, q[:4])
        a, b = max(0, int(np.floor(x-.1*w))), max(0, int(np.floor(y-.1*hh)))
        c, d = min(W, int(np.ceil(x+1.1*w))), min(H, int(np.ceil(y+1.1*hh)))
        if c-a < 10 or d-b < 10:
            continue
        crops.append(cv2.resize(im[b:d, a:c], (224,224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy())
        indices.append(i)
        g[i] = z
    for j in range(0, len(crops), 16):
        x = torch.from_numpy(np.stack(crops[j:j+16]).transpose(0,3,1,2).copy()).float().div_(255.)
        z = visual.forward_features(x.to(device)).float().cpu().numpy()
        if z.shape != (len(x),1024) or not np.isfinite(z).all():
            raise ValueError('Invalid visual embedding')
        h[indices[j:j+16]] = z
    times = np.arange(n)/FPS
    short = np.zeros(n, dtype=bool)
    for st in starts:
        short |= (times >= st) & (times < st+3.6)
    _, geom, qc = describe(h, g, short)
    return geom, qc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'media-root', 'out', 'yunet', 'repo', 'checkpoint'):
        ap.add_argument('--'+key, type=Path, required=True)
    ap.add_argument('--split', choices=['TRAIN', 'VAL', 'TEST'], default='TRAIN')
    ap.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    import torch
    import cv2
    import opensmile
    if args.limit < 0:
        ap.error('--limit must be nonnegative')
    if cv2.__version__ != '4.13.0' or version('opensmile') != '2.6.0':
        raise RuntimeError('Use historical OpenCV 4.13.0 and openSMILE 2.6.0')
    exe, probe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    if not exe or not probe:
        raise RuntimeError('FFmpeg and FFprobe required on PATH')
    rows = [r for r in read_manifest(args.manifest) if r['split'] == args.split]
    if not rows:
        raise ValueError('Empty split')
    if args.limit:
        rows = rows[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    detector = cv2.FaceDetectorYN.create(str(args.yunet.resolve()), '', (W,H), .8, .3, 5000)
    cv2.setNumThreads(2)
    visual = load_visual(args.repo, args.checkpoint, device)
    proc, emotion = load_model(device)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    with torch.inference_mode():
        for r in rows:
            path = args.out / (r['sample_id']+'.npz')
            if path.exists():
                raise FileExistsError(f'Existing feature retained: {path}')
            a = media_path(args.media_root, r['audio_path']); v = media_path(args.media_root, r['video_path'])
            ad, vd = duration(probe,a), duration(probe,v)
            if abs(ad-vd)>max(2.,min(ad,vd)*.25):
                raise ValueError('Audio/video duration mismatch')
            starts = starts_for_duration(min(ad,vd))
            eg, adv = [], []
            for start in starts:
                signal = audio_decode(exe,a,start)
                df = smile.process_signal(signal,16000)
                if df.shape != (1,88):
                    raise ValueError('Unexpected eGeMAPS columns')
                f = df.to_numpy(dtype=np.float64,copy=True)[0]; f[~np.isfinite(f)] = np.nan; eg.append(f)
                inputs = proc(signal,sampling_rate=16000,return_tensors='pt',padding=False)
                _, p = emotion(inputs.input_values.to(device)); adv.append(p[0].float().cpu().numpy())
            e = np.stack(eg); counts = np.isfinite(e).sum(0)
            audio = np.divide(np.nansum(e,axis=0),counts,out=np.full(88,np.nan),where=counts>0)
            av = np.asarray(adv,dtype=np.float64)
            if not np.isfinite(av).all() or not np.isfinite(audio).any():
                raise ValueError('Invalid audio features')
            adv6 = np.r_[av.mean(0),av.std(0)].astype(np.float32).astype(np.float64)
            geom, qc = video_features(exe,v,starts,detector,visual,device)
            meta = dict(audio_sha256=sha256(a),video_sha256=sha256(v),yunet_sha256=sha256(args.yunet),
                        efficientface_sha256=EXPECTED_SHA,starts=starts,video_qc=qc,
                        egemaps_names=[str(c) for c in df.columns])
            with path.open('xb') as stream:
                np.savez_compressed(stream,audio=audio,adv=adv6,local_all=geom[np.r_[4:10,14:20,24:30]],
                                    local_mean=geom[4:10],meta=json.dumps(meta))
            print(f'Extracted {r["sample_id"]}: {qc[1]}/{qc[0]} valid sampled frames')


if __name__ == '__main__':
    main()
