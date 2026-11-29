import sys
import torch
from utils.temporal import segments, windows
from .elmc import feature
from .ccta import align

def reader_nodes(frames,reader='ccta',scan=True):
    if reader not in ('ccta','energy','received'):raise ValueError('Unknown reader')
    if reader=='received':
        # The first received frame is treated as the causal prefix, without
        # estimating its original identity. Extra frames are clipped, missing
        # complete groups remain absent; a short final group repeats its last frame.
        nodes=[]
        hi=min(len(frames)-1,64)
        for start in range(1,hi+1,4):
            end=min(start+3,hi);indices=list(range(start,end+1))
            nodes.append(dict(start=start,end=end,segment=0,indices=indices+[end]*(4-len(indices)),padded=end-start<3))
        return nodes
    return list(windows(segments(frames),scan=scan))

def candidate_features(frames, vae, processor, family,reader='ccta',scan=True,feature_cache=None,*,progress=False):
    nodes=reader_nodes(frames,reader,scan);features=[]
    with torch.inference_mode():
        for index, node in enumerate(nodes, start=1):
            if progress:
                print(f"Reading window {index}/{len(nodes)}", file=sys.stderr, flush=True)
            cache_key=tuple(node['indices'])
            if feature_cache is not None and cache_key in feature_cache:
                features.append(feature_cache[cache_key]);continue
            content=[frames[node['indices'][0]]]+[frames[i] for i in node['indices']]
            x=processor.preprocess_video([content]).to(vae.device,torch.float32)
            z=vae.encode(x).latent_dist.mode()
            if family=='hunyuan':z=z*vae.config.scaling_factor
            else:
                mean=torch.as_tensor(vae.config.latents_mean,device=z.device).view(1,16,1,1,1)
                std=torch.as_tensor(vae.config.latents_std,device=z.device).view(1,16,1,1,1)
                z=(z-mean)/std
            value=feature(z).cpu();features.append(value)
            if feature_cache is not None:feature_cache[cache_key]=value
    values=torch.stack(features) if features else torch.empty(0,1776)
    return values,nodes

def extract(frames, vae, processor, family, codes,reader='ccta',scan=True,feature_cache=None,*,progress=False):
    values,nodes=candidate_features(frames,vae,processor,family,reader,scan,feature_cache,progress=progress)
    if reader=='received':
        soft=sum((codes[g].float()@value for g,value in enumerate(values)),torch.zeros(codes.shape[1]))
        return soft,{'route':'received_order','groups':len(nodes)}
    soft, alignment = align(values,nodes,codes,reader=reader)
    alignment['candidate_windows'] = len(nodes)
    return soft, alignment

