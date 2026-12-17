#!/usr/bin/env python3
"""Reproduce the C03 constrained spectral comparison (not ground-truth transcription)."""
import argparse,json,warnings
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

NOTES=np.array(["G2","D3","A3"])
FREQS=np.array([97.9989,146.8324,220.])
DT=.016

def classify(x,rate,times,expected):
    y=resample_poly(x,1,4)
    rate=rate/4
    L=round(.096*rate); nfft=8192; f=np.fft.rfftfreq(nfft,1/rate)
    band=(f>=65)&(f<=3300); masks=[]
    for ff in FREQS:
        tmp=[]
        for F in ff*np.linspace(.98,1.02,17):
            h=np.rint(f/F)
            tmp.append((h>=1)&(h<=15)&(abs(f-h*F)<=np.maximum(10,h*F*.007)))
        masks.append(tmp)
    scores=[]; rms=[]; cent=[]; hrel=[]
    for i,tt in enumerate(times):
        mid=round(tt*rate); start=mid-L//2
        q=y[max(start,0):start+L]
        q=np.pad(q,(max(0,-start),max(0,L-len(q)-max(0,-start))))
        rms.append(np.sqrt(np.mean(q*q)))
        p=np.abs(np.fft.rfft(q*np.hanning(L),nfft))**2
        e=p[band].sum()+1e-15
        scores.append([max(p[mask].sum() for mask in m)/e for m in masks])
        cent.append((f*p).sum()/(p.sum()+1e-15))
        F=FREQS[expected[i]]
        hrel.append([p[abs(f-j*F)<max(12,j*F*.015)].sum() for j in range(1,9)])
    scores=np.array(scores)
    S=np.log(scores+1e-5); dp=np.empty_like(S); back=np.zeros_like(S,dtype=int)
    dp[0]=S[0]; cost=1.2*(1-np.eye(3))
    for i in range(1,len(S)):
        v=dp[i-1,:,None]-cost
        back[i]=np.argmax(v,axis=0); dp[i]=S[i]+np.max(v,axis=0)
    label=np.zeros(len(S),int); label[-1]=np.argmax(dp[-1])
    for i in range(len(S)-1,0,-1):
        label[i-1]=back[i,label[i]]
    return label,scores,np.array(rms),np.array(cent),np.array(hrel)

def segments(labels):
    start=0; result=[]
    for i in range(1,len(labels)+1):
        if i==len(labels) or labels[i]!=labels[start]:
            result.append({"relative_start_s":round(start*DT,3),"relative_end_s":round(i*DT,3),"note":str(NOTES[labels[start]])})
            start=i
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--synthetic",required=True,type=Path)
    p.add_argument("--score",required=True,type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always",wavfile.WavFileWarning)
        sr,r=wavfile.read(a.reference); sr2,z=wavfile.read(a.synthetic)
    if sr!=44100 or sr2!=sr or r.ndim!=1 or z.ndim!=1 or r.dtype!=np.int16 or z.dtype!=np.int16:
        raise ValueError("Expected original 44.1 kHz mono PCM16 files")
    data=np.genfromtxt(a.score,delimiter=",",names=True,dtype=None,encoding="utf8")
    times=data["source_sample_time_s"]-8.
    expected=np.array([int(np.where(NOTES==note)[0][0]) for note in data["note"]])
    assert len(times)==500
    r=r[8*sr:16*sr].astype(float)/32768.
    z=z[:8*sr].astype(float)/32768.
    assert len(r)==8*sr and len(z)==8*sr
    rl,rs,rr,rc,rh=classify(r,sr,times,expected)
    sl,ss,srms,sc,sh=classify(z,sr,times,expected)
    active=srms>max(srms)*.03
    stable=np.ones(len(rl),dtype=bool)
    for j in np.where(np.diff(expected)!=0)[0]+1:
        stable[max(0,j-10):min(len(rl),j+10)]=False
    stable[:10]=False;stable[-10:]=False
    def corr(x,y):return float(np.corrcoef(x,y)[0,1])
    harmonics={}
    for n in [1,2]:
        i=stable&(expected==n)&active
        h1=rh[i].sum(axis=0);h2=sh[i].sum(axis=0)
        harmonics[str(NOTES[n])]={
            "reference_first_8_harmonic_energy_fraction":(h1/h1.sum()).tolist(),
            "synthetic_first_8_harmonic_energy_fraction":(h2/h2.sum()).tolist(),
            "reference_median_spectral_centroid_hz":float(np.median(rc[i])),
            "synthetic_median_spectral_centroid_hz":float(np.median(sc[i]))}
    out={"experiment":"C03 audio comparison, source 8–16 s vs synthesized first 8 s",
         "sample_frames":len(times),"stable_frames":int(stable.sum()),
         "synth_reference_pitch_class_agreement":float(np.mean(rl==sl)),
         "synth_target_pitch_class_agreement":float(np.mean(expected==sl)),
         "synth_stable_target_pitch_class_agreement":float(np.mean(expected[stable]==sl[stable])),
         "reference_segments":segments(rl),"synth_segments":segments(sl),
         "reference_synth_rms_correlation":corr(rr,srms),
         "robot_speed_synth_rms_correlation":corr(np.abs(data["robot_bow_axial_speed_mps"]),srms),
         "robot_speed_reference_rms_correlation":corr(np.abs(data["robot_bow_axial_speed_mps"]),rr),
         "harmonic_diagnostics":harmonics,
         "wav_warnings":[str(x.message) for x in notices],
         "limitations":"Constrained classifier and continuity prior; no manual score labels; shared harmonics cause ambiguity; correlations do not measure contact force."}
    txt=json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)
    print(txt)
    if a.out:a.out.write_text(txt+"\n",encoding="utf-8")
if __name__=="__main__":main()
