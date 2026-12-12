"""CPU matched C18 directional added mass benchmark and RSS probe."""
import argparse
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from tensorbem.geometry3d import TriangleMesh,icosphere
from tensorbem.shape_gradient import added_mass_value
from tensorbem.shape_directional_ad import added_mass_directional

MODES=('analytic','fd','ad')


def case(s):
    m=icosphere(s);m=TriangleMesh(m.vertices*np.array([1.6,1.,.7]),m.faces)
    d=np.random.default_rng(42).normal(size=m.vertices.shape)*.1
    return m,d


def memory(s,mode):
    torch.set_num_threads(1);m0,d0=case(0)
    for _ in range(3): added_mass_directional(m0,d0,backend=mode,quadrature_order=6)
    m,d=case(s);before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a,g=added_mass_directional(m,d,backend=mode,quadrature_order=6)
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(panels=m.panel_count,mode=mode,baseline_kib=before,peak_kib=after,delta_kib=after-before,value=a,derivative=g)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='c18_evidence.json');p.add_argument('--memory',action='store_true');p.add_argument('--probe',nargs=2);a=p.parse_args()
    torch.set_num_threads(1)
    if a.probe:
        print(json.dumps(memory(int(a.probe[0]),a.probe[1])));return
    if a.memory:
        rows=[]
        for s in (1,2):
            for mode in MODES:
                r=json.loads(subprocess.check_output([sys.executable,__file__,'--probe',str(s),mode],text=True));rows.append(r);print(r,flush=True)
        Path(a.output).write_text(json.dumps(rows,indent=2)+'\n');return
    data=dict(schema='adnum-c18/1',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,machine=platform.machine(),threads=1,dtype='float64',quadrature_order=6,timings=[],sphere=[],fd_sweep=[])
    for s in (0,1,2):
        mesh,d=case(s);ref=added_mass_directional(mesh,d,quadrature_order=6);numpy_ref=added_mass_value(mesh,dof=0,quadrature_order=6)
        for mode in MODES:
            def fn():return added_mass_directional(mesh,d,backend=mode,quadrature_order=6)
            fn();samples=[]
            for _ in range(5):
                start=time.perf_counter();v,g=fn();samples.append(time.perf_counter()-start)
            error=abs(g-ref[1])/max(abs(ref[1]),1e-30)
            value_error=abs(v-numpy_ref)/abs(numpy_ref)
            assert error<1e-6 and value_error<1e-10
            row=dict(panels=mesh.panel_count,mode=mode,seconds=samples,value=v,derivative=g,relative_derivative_error=error,relative_numpy_value_error=value_error)
            data['timings'].append(row);print(mesh.panel_count,mode,1e3*statistics.median(samples),error,flush=True)
        sphere=icosphere(s);v,g=added_mass_directional(sphere,sphere.vertices,quadrature_order=8,backend='ad')
        data['sphere'].append(dict(panels=sphere.panel_count,value=v,derivative=g,mass_error=abs(v/(2*math.pi/3)-1),derivative_error=abs(g/(2*math.pi)-1),scaling_defect=abs(g-3*v)/abs(3*v)))
        for h in (1e-3,1e-4,1e-5,1e-6,1e-7):
            # Independent NumPy quadrature finite-difference check, including mesh validation.
            plus=added_mass_value(TriangleMesh(mesh.vertices+h*d,mesh.faces),dof=0,quadrature_order=6)
            minus=added_mass_value(TriangleMesh(mesh.vertices-h*d,mesh.faces),dof=0,quadrature_order=6)
            g=(plus-minus)/(2*h)
            data['fd_sweep'].append(dict(panels=mesh.panel_count,h=h,derivative=g,relative_error=abs(g-ref[1])/abs(ref[1])))
        Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    assert data['sphere'][-1]['mass_error']<.05

if __name__=='__main__': main()
