#!/usr/bin/env python3
"""Foreground demo supervisor for Dex5-S vision teleoperation."""
import argparse
import fcntl
import json
import math
import os
import platform
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'runtime'


def local_path(value):
    p=Path(value)
    return p if p.is_absolute() else ROOT/p


def load_config(path):
    config=json.loads(local_path(path).read_text())
    config['_config_path']=str(local_path(path).resolve())
    server=config['server']
    if not 1 <= int(server['port']) <= 65535:
        raise ValueError('Invalid server port')
    if config['retarget']['hand'] not in ('left', 'right'):
        raise ValueError("retarget.hand must be 'left' or 'right'")
    if server['gl'] not in ('glfw','egl','osmesa'):
        raise ValueError('Invalid rendering backend')
    backend=config['input'].get('backend','hamer')
    if backend not in ('mediapipe','hamer'):
        raise ValueError("input.backend must be 'mediapipe' or 'hamer'")
    hardware_gain_args(config['hardware'])
    return config


def hardware_gain_args(hardware):
    arguments=[]
    for name in ('large_motor_kp','large_motor_kd','small_motor_kp','small_motor_kd'):
        if name not in hardware:
            continue
        value=hardware[name]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError(f'hardware.{name} must be a finite non-negative number')
        arguments.extend(['--dex5s-'+name.replace('_','-'),str(value)])
    return arguments


def python_path(value):
    if not value or value=='auto':
        default_env=ROOT/'envs/runtime/bin/python'
        if default_env.is_file() and os.access(default_env,os.X_OK):
            return str(default_env)
        return sys.executable
    path=local_path(value)
    if not path.is_file() or not os.access(path,os.X_OK):
        raise RuntimeError(f'Python not available: {path}. Set retarget_python/vision_python to "auto" or a valid interpreter.')
    return str(path)


def hamer_dir(config):
    override=os.environ.get('HAMER_DIR')
    if override:
        return local_path(override)
    return local_path(config['input'].get('hamer_dir','third_party/hamer'))


def cuda_available(config, python):
    result = subprocess.run(
        [python, '-c', 'import torch; print(int(torch.cuda.is_available()))'],
        cwd=ROOT, env=child_env(config, python, [ROOT/'vision']),
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"CUDA 检测失败：{result.stderr.strip()}")
    return result.stdout.strip().endswith('1')


def vision_backend(config):
    inp = config['input']
    if inp.get('backend', 'hamer') == 'mediapipe' or inp['device'] == 'cpu':
        return 'mediapipe'
    if cuda_available(config, python_path(config.get('vision_python', 'auto'))):
        return 'hamer'
    print('未检测到可用的 CUDA 独显，自动切换到 MediaPipe（CPU）。', file=sys.stderr)
    return 'mediapipe'


def child_env(config,python,extra_pythonpath=()):
    env=dict(os.environ)
    paths=[str(ROOT),str(ROOT/'third_party/unitree_sdk2_python')]+[str(p) for p in extra_pythonpath]
    env['PYTHONPATH']=os.pathsep.join(paths)
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONNOUSERSITE']='1'
    env['PYTHONUNBUFFERED']='1'
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    env['MUJOCO_GL']=config['server']['gl']
    env['PATH']=str(Path(python).parent)+os.pathsep+env.get('PATH','')
    if config['server'].get('display'):
        env['DISPLAY']=config['server']['display']
    return env


def commands(config,mode,no_hardware=False):
    rp=python_path(config['retarget_python'])
    wp=python_path(config.get('vision_python','auto'))
    server=config['server'];hardware=config['hardware'];retarget=config['retarget'];inp=config['input']
    entry=[rp,'-c','from showcase import server; server.main()'] if config.get('compiled_modules') else [rp,'-m','showcase.server']
    command=entry+['--host',server['host'],'--port',str(server['port']),
             '--hand',retarget['hand'],'--config',str(local_path(retarget['config'])),
             '--gl',server['gl'],'--width',str(server['width']),'--height',str(server['height']),
             '--dex5s-dds-domain',str(hardware['dds_domain']),'--dex5s-command-hz',str(hardware['command_hz']),
             '--dex5s-gain-scale',str(hardware.get('gain_scale',1.)),'--dex5s-startup-ramp',str(hardware['startup_ramp'])]
    command.extend(hardware_gain_args(hardware))
    command.extend(['--camera-config',config.get('_config_path',str(ROOT/'config/exhibition.json')),
                    '--input-mode',mode,'--camera-status',str(ROOT/'runtime/camera-status.json')])
    if hardware['dds_interface']:
        command.extend(['--dex5s-dds-interface',hardware['dds_interface']])
    if mode!='live' or no_hardware or not hardware['allow']:
        command.append('--no-hardware')
    backend=vision_backend(config)
    host='127.0.0.1' if server['host']=='0.0.0.0' else server['host']
    camera=str(local_path(inp['video'])) if mode=='video' else str(inp['camera'])
    common_args=['--camera',camera,'--width',str(inp['width']),
                 '--height',str(inp['height']),'--ema-alpha',str(inp['ema_alpha']),
                 '--runtime-config',str(local_path(config.get('_config_path','config/exhibition.json'))),
                 '--conf',str(inp.get('confidence',.3)),
                 '--device',inp['device'],'--showcase-url',f'http://{host}:{server["port"]}','--no-visualize']
    if inp['mirror']:
        common_args.append('--mirror')
    if mode=='live':
        common_args.extend(['--live-camera-config',str(local_path(config.get('_config_path','config/exhibition.json'))),
                            '--camera-status',str(RUNTIME/'camera-status.json')])
    vision_entry=[wp,'-c','import vision_runner; vision_runner.main()'] if config.get('compiled_modules') else [wp,str(ROOT/'vision/vision_runner.py')]
    vision_entry.extend(['--backend',backend,'--hand',retarget['hand'],'--fps',str(inp.get('fps',60))])
    extra_args=[]
    extra_paths=[ROOT/'vision']
    if backend=='hamer':
        hdir=hamer_dir(config)
        extra_paths.append(hdir)
        extra_args.extend(['--hamer-dir',str(hdir)])
        if inp.get('hamer_ckpt'):
            extra_args.extend(['--hamer-ckpt',str(local_path(inp['hamer_ckpt']))])
        if inp.get('hamer_trt'):
            extra_args.extend(['--hamer-trt',str(local_path(inp['hamer_trt']))])
    vision_env=child_env(config,wp,extra_pythonpath=extra_paths)
    return [
        dict(name='showcase',command=command,cwd=ROOT,env=child_env(config,rp)),
        dict(name='vision',backend=backend,command=vision_entry+common_args+extra_args,cwd=ROOT,env=vision_env),
    ]


def url(config):
    server=config['server'];host='127.0.0.1' if server['host']=='0.0.0.0' else server['host']
    return f'http://{host}:{server["port"]}'


def camera_probe_code(camera,width,height):
    return f'''import cv2,time
c=cv2.VideoCapture({camera!r})
try:
    assert c.isOpened(), "Cannot open camera"
    c.set(cv2.CAP_PROP_FRAME_WIDTH,{int(width)})
    c.set(cv2.CAP_PROP_FRAME_HEIGHT,{int(height)})
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        ok,frame=c.read()
        if ok and frame is not None and frame.ndim==3 and frame.shape[2]==3:
            print("camera frame OK",flush=True)
            break
        time.sleep(.05)
    else:
        raise RuntimeError("No color frame received during camera warm-up")
finally:
    c.release()
'''


def probe(config,mode,no_hardware=False,check_camera=True):
    children=commands(config,mode,no_hardware)
    asset_dir='assets/robots/unitree_dex5s'
    hand=config['retarget']['hand']
    required=[f'{asset_dir}/dex5s_{hand}_urdf.urdf',config['retarget']['config'], 'showcase/static/index.html']
    if config['server'].get('renderer')=='mujoco':
        required.append(f'{asset_dir}/dex5s_{hand}_mujoco.xml')
    backend=children[1]['backend']
    if backend=='hamer':
        if not config['input'].get('hamer_trt'):
            hdir=hamer_dir(config)
            if not (hdir/'hamer').is_dir():
                raise RuntimeError(
                    f'Missing HaMeR repository at {hdir}. '
                    'Clone upstream: git clone https://github.com/geopavlakos/hamer.git third_party/hamer '
                    '(or set input.hamer_trt to a compiled TensorRT FP16 engine).'
                )
    if mode=='video':
        if not config['input'].get('video'):
            raise RuntimeError('input.video is empty in config/exhibition.json; set a video file path for --mode video')
        required.append(config['input']['video'])
    for item in required:
        if not local_path(item).exists():
            raise RuntimeError(f'Missing asset: {item}')
    for child in children:
        if child['name']=='showcase':
            code="import cv2,retarget,showcase.server,showcase.calibration_session; print('retarget + three.js sim imports OK')"
            if mode=='live' and config['hardware']['allow'] and not no_hardware:
                code+='; import unitree_sdk2py; print("SDK imports OK")'
        elif backend=='mediapipe':
            code="import cv2,mediapipe,torch; print('mediapipe vision imports OK')"
        elif backend=='hamer':
            code="import torch,cv2,mediapipe; print('hamer vision imports OK; CUDA:',torch.cuda.is_available())"
            if config['input'].get('hamer_trt'):
                code+='; import tensorrt; print("TensorRT OK")'
            if config['input']['device']!='cpu':
                code+='; assert torch.cuda.is_available(), "CUDA unavailable"'
        if config.get('compiled_modules'):
            module='showcase.server' if child['name']=='showcase' else 'vision_runner'
            code+=f'; import {module}; assert hasattr({module}, "__compiled__"), "Compiled entry missing"'
        run=subprocess.run([child['command'][0],'-c',code],cwd=child['cwd'],env=child['env'],capture_output=True,text=True,timeout=90)
        if run.returncode:
            raise RuntimeError(f'{child["name"]} dependency check failed:\n{run.stderr[-2500:]}')
        print(run.stdout.strip(),flush=True)
    if config['server'].get('renderer','viser')=='mujoco' and config['server']['gl']=='glfw' and not children[0]['env'].get('DISPLAY'):
        raise RuntimeError('GLFW needs DISPLAY. Launch from desktop terminal or configure server.display.')
    if mode=='live' and check_camera:
        source=str(config['input']['camera'])
        camera=int(source) if source.isdecimal() else source
        child=children[-1]
        code=camera_probe_code(camera,config['input']['width'],config['input']['height'])
        run=subprocess.run([child['command'][0],'-c',code],cwd=child['cwd'],env=child['env'],capture_output=True,text=True,timeout=15)
        if run.returncode:
            raise RuntimeError(f'Camera check failed ({source}); choose a working input.camera in config/exhibition.json\n{run.stderr[-1500:]}')
        print(run.stdout.strip(),flush=True)
    iface=config['hardware']['dds_interface']
    if mode=='live' and config['hardware']['allow'] and not no_hardware and iface and not (Path('/sys/class/net')/iface).exists():
        raise RuntimeError(f'DDS interface not found: {iface}')
    print(f'Preflight passed ({mode}); no hardware connected or driven.',flush=True)
    return children


def process_stamp(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (FileNotFoundError,IndexError):
        return None


def control_stop(address):
    for action in ('stop','disconnect'):
        try:
            req=Request(address+'/api/hardware',data=json.dumps({'action':action,'client':'supervisor'}).encode(),headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=2) as r:
                r.read()
        except Exception:
            pass


def run(config,mode,no_hardware):
    RUNTIME.mkdir(exist_ok=True)
    lock=(RUNTIME/'supervisor.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('This bundle is already running; use ./stop.sh first')
    # Keep the device picker reachable even if the configured camera is absent.
    children=probe(config,mode,no_hardware,check_camera=mode!='live')
    camera_status=RUNTIME/'camera-status.json'
    def input_status(status,message):
        temporary=camera_status.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(camera=str(config['input']['camera']),status=status,message=message)))
        temporary.replace(camera_status)
    input_status('starting' if mode=='live' else mode,
                 '正在打开相机并加载模型…' if mode=='live' else '当前为演示或视频模式，切换相机请使用实时模式。')
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind((config['server']['host'],int(config['server']['port'])))
    stopping=[False]
    def stop_signal(*_):
        stopping[0]=True
    old_signals={sig:signal.signal(sig,stop_signal) for sig in (signal.SIGINT,signal.SIGTERM)}
    processes=[];handles=[];exit_code=0
    pidfile=RUNTIME/'supervisor.json'
    state=dict(pid=os.getpid(),stamp=process_stamp(os.getpid()),root=str(ROOT),url=url(config),mode=mode)
    pidfile.write_text(json.dumps(state,indent=2))
    try:
        for child in children:
            if stopping[0]:
                break
            log=(RUNTIME/(child['name']+'.log')).open('a')
            log.write(f'\n--- started {time.strftime("%Y-%m-%d %H:%M:%S")} ---\n');log.flush()
            proc=subprocess.Popen(child['command'],cwd=child['cwd'],env=child['env'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append(proc);handles.append(log)
            if child['name']=='showcase':
                deadline=time.monotonic()+30
                while not stopping[0]:
                    if proc.poll() is not None:
                        raise RuntimeError('Showcase exited; inspect runtime/showcase.log')
                    try:
                        with urlopen(url(config)+'/api/state',timeout=1) as r:
                            json.load(r)
                        break
                    except Exception:
                        if time.monotonic()>deadline:
                            raise RuntimeError('Showcase startup timeout; inspect runtime/showcase.log')
                        time.sleep(.2)
        print(f'Open {url(config)} | mode={mode} | Ctrl+C or ./stop.sh to stop',flush=True)
        deadline=time.monotonic()+config['startup_timeout']
        first_frame=False
        failed_input=False
        last_config_check=0
        while not stopping[0]:
            if mode=='live' and time.monotonic()-last_config_check>.3:
                last_config_check=time.monotonic()
                changed=load_config(config.get('_config_path','config/exhibition.json'))
                config=changed
            for index,proc in enumerate(processes):
                if proc.poll() is not None:
                    if mode=='live' and index==1:
                        if not failed_input:
                            input_status('failed','视觉输入已停止，请选择彩色相机并点击切换，或检查日志。')
                            print('Visual input exited; the webpage remains available for camera selection.',flush=True)
                            failed_input=True
                    else:
                        raise RuntimeError('A demo process exited. Both processes will stop; inspect runtime/*.log')
            if not first_frame and not failed_input:
                with urlopen(url(config)+'/api/state',timeout=2) as r:
                    frame=json.load(r)
                first_frame=frame.get('frame_id') is not None
                if first_frame:
                    print('First synchronized frame received.',flush=True)
                elif time.monotonic()>deadline:
                    if mode=='live':
                        # The live input publishes its own status and keeps the
                        # models loaded while waiting for a usable camera.
                        failed_input=True
                    else:
                        raise RuntimeError('No input frame before startup timeout; inspect runtime/vision.log')
            time.sleep(.2)
    except Exception as exc:
        print(str(exc),file=sys.stderr,flush=True)
        exit_code=1
    finally:
        # Only send release to a still-running server process created by this supervisor.
        if processes and processes[0].poll() is None:
            control_stop(url(config))
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
        for proc in reversed(processes):
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        for handle in handles:
            handle.close()
        pidfile.unlink(missing_ok=True)
        for sig,handler in old_signals.items():
            signal.signal(sig,handler)
        lock.close()
    return 0 if stopping[0] else exit_code


def stop():
    path=RUNTIME/'supervisor.json'
    if not path.exists():
        print('Demo is not running.');return
    data=json.loads(path.read_text())
    if data['root']!=str(ROOT) or process_stamp(data['pid'])!=data['stamp']:
        raise RuntimeError('Stale process record; refusing to signal an unrelated process')
    os.kill(data['pid'],signal.SIGTERM)
    deadline=time.monotonic()+40
    while path.exists() and time.monotonic()<deadline:
        time.sleep(.1)
    if path.exists():
        raise RuntimeError('Shutdown not complete; inspect runtime logs')
    print('Demo stopped; hardware release requested before process shutdown.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','check','stop','status'])
    parser.add_argument('--config',default='config/exhibition.json')
    parser.add_argument('--mode',choices=['live','video'],default='live')
    parser.add_argument('--hand',choices=['left','right'],default=None,help='Override retarget hand side (left or right)')
    parser.add_argument('--backend',choices=['mediapipe','hamer'],default=None,help='Override vision backend')
    parser.add_argument('--no-hardware',action='store_true')
    parser.add_argument('--python',help='Override both Python interpreters for local validation')
    parser.add_argument('--display',help='Override DISPLAY for rendering')
    args=parser.parse_args()
    try:
        if args.action=='stop':
            stop()
        elif args.action=='status':
            p=RUNTIME/'supervisor.json'
            if not p.exists():
                print('Not running')
            else:
                data=json.loads(p.read_text());print('Running' if process_stamp(data['pid'])==data['stamp'] else 'Stale record');print(json.dumps(data,indent=2))
        else:
            config=load_config(args.config)
            if args.hand:
                config['retarget']['hand']=args.hand
            if args.backend:
                config['input']['backend']=args.backend
            if args.python:
                config['retarget_python']=config['vision_python']=args.python
            if args.display:
                config['server']['display']=args.display
            if args.action=='check':
                probe(config,args.mode,args.no_hardware)
            else:
                while True:
                    result=run(config,args.mode,args.no_hardware)
                    if result!=75:
                        return result
                    config=load_config(args.config)
                    if args.hand:
                        config['retarget']['hand']=args.hand
                    if args.backend:
                        config['input']['backend']=args.backend
                    if args.python:
                        config['retarget_python']=config['vision_python']=args.python
                    if args.display:
                        config['server']['display']=args.display
    except Exception as exc:
        print(str(exc),file=sys.stderr);return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
