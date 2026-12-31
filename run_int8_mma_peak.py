#!/usr/bin/env python3
"""Measure the LG210 native INT8 MMA pipeline, with checked output."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess


def print_summary(report,out):
    width=78
    print('-'*width)
    print('{:<6} {:>10}    {:<18} {:>12}'.format('trial','seconds','best kernel','TOPS'))
    print('-'*width)
    for row in report['trials']:
        seconds=row['device_ms_per_launch']*report['launches_per_trial']/1000
        print('{:<6d} {:>10.3f}    {:<18} {:>12.3f}'.format(
              row['trial'],seconds,'mma8x8x16',row['tops']))
    print('-'*width)
    print('Device         : 9A1000 ({})'.format(report['device']['name']))
    print('Compute units  : {}'.format(report['device']['compute_units']))
    print('Clock          : {:.3f} GHz (reported)'.format(report['device']['clock_mhz']/1000))
    print('Average        : {:.3f} TOPS'.format(report['mean_tops']))
    print('='*width)
    print('Evidence       : '+str(out),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,help='Matching LACm root containing lib/ and lib/llvm/lib/')
    parser.add_argument('--out',type=Path,help='New result directory')
    parser.add_argument('--build-only',action='store_true',help='Compile the host program without executing GPU code')
    args=parser.parse_args()
    base=Path(__file__).resolve().parent
    if platform.machine() not in ('loongarch64','loong64'):
        raise RuntimeError('Run on the target Linux LoongArch64 host')
    candidates=([args.runtime.expanduser()] if args.runtime else
                [base/'runtime']+list(Path('/opt').glob('lacm-*'))+
                list(Path.home().glob('9a1000-*/lacm-runtime-and-tools/opt/lacm-*')))
    runtimes=sorted({p.resolve() for p in candidates
              if (p/'lib/liblsocl64.so.0').is_file() and (p/'lib/llvm/lib/libLLVM-18rc.so').is_file()})
    if len(runtimes)!=1:
        raise RuntimeError('Specify one complete matching LACm root with --runtime /path/to/lacm-0.1.0')
    runtime=runtimes[0]
    env=os.environ.copy()
    env['LD_LIBRARY_PATH']=':'.join([str(runtime/'lib'),str(runtime/'lib/llvm/lib')]
                                   +([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    env['OCL_ICD_FILENAMES']=str(runtime/'lib/liblsocl64.so.0')
    env['LC_ALL']='C'
    out=(args.out or base/'results'/datetime.now(timezone.utc).strftime('mma-%Y%m%dT%H%M%S.%fZ')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    binary=out/'build/int8_mma_peak'
    binary.parent.mkdir(exist_ok=True)
    build=['g++','-O2','-std=c++11','-I'+str(base/'deps/include'),str(base/'int8_mma_peak.cpp'),
           '-l:libOpenCL.so.1','-o',str(binary)]
    report={'measurement_completed':False,'started_at':datetime.now(timezone.utc).isoformat(),
            'scope':'register-resident native dense INT8 MMA pipeline throughput',
            'instruction':'v_mma.8816.i8.i8.i32','matrix_shape':[8,8,16],
            'chains':16,'subgroup_size':32,'local_size':256,'groups':256,
            'iterations':65536,'launches_per_trial':5,'trials':[],
            'operations_per_launch':(256*256//32)*16*65536*2*8*8*16,
            'timer':'OpenCL profiling event START to END; host clock also recorded',
            'hostname':platform.node(),'runtime':str(runtime),'build_command':build,'command':[str(binary),'65536','256','5'],
            'source_sha256':{p:hashlib.sha256((base/p).read_bytes()).hexdigest()
                             for p in ('int8_mma_peak.cpp','int8_mma_peak.cl')}}
    print('='*78)
    print('9A1000 INT8 MMA COMPUTE TEST')
    print('='*78)
    print('PCI device     : 0014:9a10')
    print('Data type      : INT8 (INT32 accumulation)')
    print('Trials         : 3')
    print('Kernel iters   : {}'.format(report['launches_per_trial']))
    print('MMA repeats    : {} per launch, {} chains'.format(report['iterations'],report['chains']))
    print('Timer          : GPU events (seconds = total per trial)',flush=True)
    try:
        with (out/'build.log').open('w') as log:
            p=subprocess.run(build,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=120)
        if p.returncode:raise RuntimeError('Build failed; inspect '+str(out/'build.log'))
        report['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
        report['build_completed']=True
        if args.build_only:
            print('Build PASS; GPU program was not executed. Evidence: '+str(out),flush=True)
            return
        with (out/'measurement.log').open('w') as log:
            p=subprocess.run(report['command'],cwd=str(base),env=env,stdout=log,
                             stderr=subprocess.STDOUT,timeout=120)
        raw=(out/'measurement.log').read_text(errors='replace')
        if p.returncode:
            print(raw,end='',flush=True)
            raise RuntimeError('Native MMA benchmark failed, exit code '+str(p.returncode))
        if 'validation=PASS checked=2097152' not in raw or 'POST_TIMING_VALIDATION=PASS checked=2097152' not in raw:
            raise RuntimeError('Missing full pre/post timing validation')
        if 'ops_per_launch='+str(report['operations_per_launch']) not in raw:
            raise RuntimeError('Operation count mismatch')
        rows=re.findall(r'trial=(\d+) ms_per_launch=([0-9.]+) wall_ms_per_launch=([0-9.]+) TOPS=([0-9.]+)',raw)
        if [int(r[0]) for r in rows]!=[1,2,3]:raise RuntimeError('Expected three complete timing trials')
        for trial,ms,wall,tops in rows:
            ms,wall,tops=float(ms),float(wall),float(tops)
            if ms<=0 or wall<=0 or not math.isclose(tops,report['operations_per_launch']/ms/1e9,rel_tol=1e-6):
                raise RuntimeError('Invalid timing or throughput accounting')
            report['trials'].append({'trial':int(trial),'device_ms_per_launch':ms,
                                     'host_ms_per_launch':wall,'tops':tops})
        metadata=re.search(r'^device_name=(\S+) compute_units=(\d+) clock_mhz=(\d+)$',raw,re.M)
        if metadata is None:raise RuntimeError('Missing device metadata; inspect '+str(out/'measurement.log'))
        report['device']={'name':metadata[1],'compute_units':int(metadata[2]),'clock_mhz':int(metadata[3])}
        values=[r['tops'] for r in report['trials']]
        report.update(measurement_completed=True,validation='all 16 accumulators checked before and after timing',
                      checked_elements_per_validation=2097152,max_tops=max(values),
                      median_tops=statistics.median(values),mean_tops=statistics.mean(values))
        print_summary(report,out)
    finally:
        report['finished_at']=datetime.now(timezone.utc).isoformat()
        (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
