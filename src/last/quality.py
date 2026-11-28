"""Explicit paired RGB fidelity metrics; not a replacement for official VBench."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from .video import load_mp4

def fidelity(reference,marked):
    if len(reference)!=len(marked) or not reference:raise ValueError('Pair must have the same nonzero frame count')
    errors=[];ssims=[]
    for left,right in zip(reference,marked):
        a=np.asarray(left,dtype=np.float64)/255;b=np.asarray(right,dtype=np.float64)/255
        if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or min(a.shape[:2])<11:raise ValueError('Expected matched RGB frames at least11square')
        errors.append(float(np.mean((a-b)**2)))
        filt=lambda x:gaussian_filter(x,sigma=(1.5,1.5,0),truncate=10/3,mode='reflect')
        ma,mb=filt(a),filt(b);va=filt(a*a)-ma*ma;vb=filt(b*b)-mb*mb;cov=filt(a*b)-ma*mb
        score=((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
        ssims.append(float(score[5:-5,5:-5].mean()))
    mse=float(np.mean(errors))
    return dict(frames=len(errors),rgb_mse=mse,psnr_db=-10*math.log10(mse) if mse else None,identical=mse==0,ssim=float(np.mean(ssims)),definition='PSNR from global RGB MSE in[0,1]; SSIM11x11 Gaussian sigma1.5 population covariance valid centers, mean RGB and frames; identical PSNR is +infinity represented by null+identical=true')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--run', type=Path, help='Generation directory with a completed receipt and both MP4 hashes')
    selection.add_argument('--reference', type=Path)
    p.add_argument('--marked', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if (a.reference is None) != (a.marked is None):
        p.error('Use --run alone or supply both --reference and --marked')
    paths = {'reference': a.reference, 'marked': a.marked}
    receipt = None
    if a.run is not None:
        receipt_path = a.run / 'receipt.json'
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get('status') not in ('completed', 'generated') or not all(receipt.get(k + '_sha256') for k in paths):
            p.error('Expected a completed run with reference and marked MP4 fingerprints')
        if a.output.exists() or a.output.is_symlink():
            p.error('Choose a new output file for the verified run')
        paths = {k: a.run / (k + '.mp4') for k in paths}
    if any(a.output.resolve() == path.resolve() for path in paths.values()):
        p.error('Choose an output separate from the input videos')
    hashes = {k + '_sha256': hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}
    if receipt is not None and any(receipt[k] != v for k, v in hashes.items()):
        p.error('An MP4 differs from the generation receipt')
    result = fidelity(load_mp4(paths['reference']), load_mp4(paths['marked']))
    result.update(**hashes, scope='paired fidelity, not V-score or temporal perceptual quality')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x' if receipt is not None else 'w', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
