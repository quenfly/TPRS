"""Unified experimental support estimator for simulation and measured inputs.

Input: time-zero-corrected, background-removed signed observations, sampling
metadata and an independent response library. No scene labels or GT arguments.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import RegularGridInterpolator

from .reference import ReferenceLibrary, TargetProtectedWeighter, ReferenceNode

DEFAULT=dict(velocity_m_ns=.113,fit_dt_ns=.027,time_end_ns=3.5,spatial_step_m=.008,
             edge_margin_m=0.,candidate_depths_m=[.05,.15,.01],fit_depth_m=[.025,.168],
             reference_depth_m=[.025,.175],time_stride=4,maximum_atoms=12,
             minimum_gain=.01,lateral_exclusion_m=.020,threshold_fraction=.5,
             depth_rule='first_supported_peak',
             spectral_floor=.001,spectral_clip=[.25,4.],spectral_smooth_bins=10,folds=4,
             protection=dict(lateral_inner_halfwidth_m=.016,lateral_outer_halfwidth_m=.024,
                 depth_inner_halfwidth_m=.020,depth_outer_halfwidth_m=.028,
                 attenuation_alpha=.5,application_depth_m=[.025,.18]))

class UnifiedProtector:
    def __init__(self,library,config=None):
        self.config=json.loads(json.dumps(DEFAULT if config is None else config))
        self.original=library;self.library=None;self.cache={};self.threshold=None
        self.t=np.arange(0,self.config['time_end_ns'],self.config['fit_dt_ns'])
        v=self.config['velocity_m_ns'];stride=self.config['time_stride']
        a,b=self.config['fit_depth_m'];self.fi=np.flatnonzero((self.t>=2*a/v)&(self.t<=2*b/v))[::stride]
        a,b=self.config['reference_depth_m'];self.ri=np.flatnonzero((self.t>=2*a/v)&(self.t<=2*b/v))[::stride]

    def observation(self,signed,lateral_m,dt_ns):
        x=np.asarray(lateral_m,float);a=np.asarray(signed,float)
        if a.shape[0]!=len(x) or np.any(np.diff(x)<=0):raise ValueError('Require increasing lateral coordinates and (trace,time) data.')
        if (a.shape[1]-1)*dt_ns<2*self.config['reference_depth_m'][1]/self.config['velocity_m_ns']:
            raise ValueError('Observed time coverage does not span the reference-energy support.')
        times=np.arange(a.shape[1])*dt_ns
        s=np.stack([np.interp(self.t,times,row,left=0,right=0) for row in a])
        s-=s.mean(axis=0,keepdims=True)
        return dict(signed=s,x=x)

    def _power(self,a):
        p=np.sum(abs(np.fft.rfft(a*np.hanning(a.shape[1]),n=2048,axis=1))**2,axis=0)
        return p/(p.max() or 1.)

    def adapt(self,observations):
        """One pooled spectral transfer per acquisition, identical rule in both domains."""
        powers=[self._power(p['signed']) for p in observations if np.any(p['signed'])]
        f=np.fft.rfftfreq(2048,self.config['fit_dt_ns']);grid=np.linspace(0,10,2049)
        native=[];reference=[]
        for n in self.original.nodes:
            a=np.stack([np.interp(self.t,n.time_ns,row,left=0,right=0) for row in n.signed_response])
            native.append((n,a));reference.append(self._power(a))
        r=np.median(reference,axis=0);o=np.median(powers,axis=0) if powers else r.copy()
        floor=self.config['spectral_floor'];ratio=np.sqrt((np.interp(grid,f,o)+floor)/(np.interp(grid,f,r)+floor))
        ratio=np.clip(ratio,*self.config['spectral_clip'])
        ratio=np.exp(gaussian_filter1d(np.log(ratio),self.config['spectral_smooth_bins']))
        nodes=[];nfft=2**int(np.ceil(np.log2(len(self.t)*2)))
        ff=np.fft.rfftfreq(nfft,self.config['fit_dt_ns']);fil=np.interp(ff,grid,ratio)
        for n,a in native:
            adapted=np.fft.irfft(np.fft.rfft(a,n=nfft,axis=1)*fil,n=nfft,axis=1)[:,:len(self.t)]
            nodes.append(ReferenceNode(n.family,n.nominal_depth_m,n.center_m,n.lateral_m,self.t,adapted))
        self.library=ReferenceLibrary(nodes);self.cache.clear()
        self.spectrum=dict(frequency_GHz=grid,amplitude_filter=ratio,
                           observed_power=np.interp(grid,f,o),reference_power=np.interp(grid,f,r))
        return self.spectrum

    def atom(self,x,position,depth,family):
        """Evaluate translated templates directly, without intermediate aperture clipping."""
        nodes=self.library.families[family];ds=np.array([n.nominal_depth_m for n in nodes])
        hi=min(int(np.searchsorted(ds,depth)),len(nodes)-1);lo=max(0,hi-1)
        if abs(ds[hi]-depth)<1e-10:lo=hi
        fraction=0 if hi==lo else (depth-ds[lo])/(ds[hi]-ds[lo]);responses=[]
        for n in [nodes[lo],nodes[hi]]:
            xx,tt=np.meshgrid(x-position+n.center_m,self.t-2*(depth-n.nominal_depth_m)/self.config['velocity_m_ns'],indexing='ij')
            interp=RegularGridInterpolator((n.lateral_m,n.time_ns),n.signed_response,bounds_error=False,fill_value=0.)
            responses.append(interp(np.stack([xx,tt],axis=-1)))
        a=(1-fraction)*responses[0]+fraction*responses[1]
        a-=a.mean(axis=0,keepdims=True)
        return a,hilbert(a,axis=1).imag

    def bank(self,x):
        key=tuple(np.round(x,10))
        if key in self.cache:return self.cache[key]
        cfg=self.config;positions=np.arange(x[0]+cfg['edge_margin_m'],x[-1]-cfg['edge_margin_m']+1e-10,cfg['spatial_step_m'])
        d0,d1,step=cfg['candidate_depths_m'];blocks=[];meta=[]
        for d in np.arange(d0,d1+step/2,step):
            for fam in self.library.families:
                for pos in positions:
                    a,b=self.atom(x,pos,float(d),fam)
                    pair=np.column_stack([a[:,self.fi].ravel(),b[:,self.fi].ravel()]);u,s,_=np.linalg.svd(pair,full_matrices=False)
                    if s[0]<1e-15:continue
                    u[:,s<s[0]*1e-8]=0;blocks.append(u)
                    meta.append(dict(position_m=float(pos),depth_m=float(d),family=fam))
        M=np.array(blocks);flat=M.transpose(1,0,2).reshape(len(x)*len(self.fi),-1)
        result=M,flat,meta;self.cache[key]=result
        return result

    def fit(self,observation,depth_m=None):
        cfg=self.config;x=observation['x'];s=observation['signed']
        if not np.any(s):return dict(score=0.,estimates=[],zero_input=True)
        xn=np.arange(x[0],x[-1]+1e-12,cfg['spatial_step_m'])
        obs=np.stack([np.interp(xn,x,s[:,j]) for j in range(s.shape[1])],axis=1)
        obs-=obs.mean(axis=0,keepdims=True)
        y=obs[:,self.fi].ravel();power=float(np.sum(obs[:,self.ri]**2));local=float(y@y)
        M,flat,meta=self.bank(xn)
        if depth_m is not None:
            ids=np.array([i for i,e in enumerate(meta) if abs(e['depth_m']-depth_m)<1e-9])
            M=M[ids];flat=M.transpose(1,0,2).reshape(len(y),-1);meta=[meta[i] for i in ids]
        positions=np.array([e['position_m'] for e in meta])
        residual=y.copy();blocked=np.zeros(len(meta),bool);chosen=[];steps=[]
        for _ in range(cfg['maximum_atoms']):
            gains=np.sum((flat.T@residual).reshape(-1,2)**2,axis=1);gains[blocked]=-1;j=int(np.argmax(gains))
            if gains[j]/power<cfg['minimum_gain']:break
            chosen.append(j);A=np.column_stack([M[k] for k in chosen]);c=np.linalg.lstsq(A,y,rcond=1e-9)[0]
            residual=y-A@c;steps.append(dict(**meta[j],gain_fraction=float(gains[j]/power)))
            blocked|=abs(positions-positions[j])<cfg['lateral_exclusion_m']-1e-12
        return dict(score=float(max(0,local-residual@residual)/power),estimates=steps,zero_input=False)

    def check_candidates(self,observation,fit):
        x=observation['x'];obs=observation['signed'];est=fit['estimates'];pairs=[]
        if not est:return [],None
        for e in est:
            a,b=self.atom(x,e['position_m'],e['depth_m'],e['family']);pairs.append(np.stack([a[:,self.fi],b[:,self.fi]],axis=-1))
        A=np.concatenate(pairs,axis=-1);norms=np.maximum(np.linalg.norm(A.reshape(-1,A.shape[-1]),axis=0),1e-15);A/=norms
        Y=obs[:,self.fi];coef=np.linalg.lstsq(A.reshape(-1,A.shape[-1]),Y.ravel(),rcond=1e-9)[0]/norms
        phases=np.arctan2(coef[1::2],coef[::2]);gains=[]
        for fold in range(self.config['folds']):
            test=np.arange(len(x))%self.config['folds']==fold;train=~test
            Atr=A[train].reshape(-1,A.shape[-1]);Ate=A[test].reshape(-1,A.shape[-1]);ytr=Y[train].ravel();yte=Y[test].ravel()
            ref=float(np.sum(obs[test][:,self.ri]**2));c=np.linalg.lstsq(Atr,ytr,rcond=1e-9)[0]
            err=float(np.sum((yte-Ate@c)**2));row=[]
            for j in range(len(est)):
                mask=np.ones(A.shape[-1],bool);mask[2*j:2*j+2]=False
                c=np.linalg.lstsq(Atr[:,mask],ytr,rcond=1e-9)[0]
                row.append((float(np.sum((yte-Ate[:,mask]@c)**2))-err)/ref if ref else 0.)
            gains.append(row)
        gains=np.array(gains);q=np.maximum(gains.mean(axis=0),0)
        theta=float(np.angle(np.sum(q*np.exp(1j*phases))))
        rows=[]
        for j,e in enumerate(est):
            projection=float(np.cos(phases[j]-theta));predictive=bool(np.all(gains[:,j]>0))
            rows.append(dict(**e,phase_degrees=float(np.degrees(phases[j])),phase_projection=projection,
                predictive_gains=gains[:,j].tolist(),predictive= predictive,
                phase_consistent=bool(predictive and projection>0)))
        return rows,float(np.degrees(theta))

    def calibrate(self):
        rows=[]
        for n in self.library.nodes:
            a=n.signed_response.copy();a-=a.mean(axis=0,keepdims=True)
            fit=self.fit(dict(signed=a,x=n.lateral_m),depth_m=n.nominal_depth_m)
            rows.append(dict(family=n.family,depth_m=n.nominal_depth_m,score=fit['score']))
        self.threshold=self.config['threshold_fraction']*min(r['score'] for r in rows)
        return dict(threshold=self.threshold,formula='0.5 min Q_cal',nodes=rows)

    def estimate(self,observation):
        d0,d1,step=self.config['candidate_depths_m'];planes=[]
        if not np.any(observation['signed']):
            return dict(score=0.,accepted=False,zero_input=True,reference_phase_degrees=None,
                        candidates=[],estimates=[],accepted_depth_m=None,depth_scores=[])
        for d in np.arange(d0,d1+step/2,step):
            planes.append(dict(depth_m=float(d),**self.fit(observation,depth_m=float(d))))
        chosen=None
        for i,row in enumerate(planes):
            left=planes[i-1]['score'] if i else -np.inf
            right=planes[i+1]['score'] if i+1<len(planes) else -np.inf
            if row['score']>=self.threshold and row['score']>=left and row['score']>=right:
                chosen=row;break
        fit=chosen if chosen else max(planes,key=lambda r:r['score'])
        checked,phase=self.check_candidates(observation,fit) if chosen else ([],None)
        accepted=bool(chosen and checked)
        return dict(score=fit['score'],accepted=accepted,zero_input=fit['zero_input'],reference_phase_degrees=phase,
                    candidates=checked,estimates=[e for e in checked if e['phase_consistent']] if accepted else [],
                    accepted_depth_m=chosen['depth_m'] if chosen else None,
                    depth_scores=[dict(depth_m=r['depth_m'],score=r['score']) for r in planes])

    def weights(self,estimates,lateral_m,depth_m):
        return TargetProtectedWeighter(dict(protection=self.config['protection']),self.library).protection_field(estimates,lateral_m,depth_m)
