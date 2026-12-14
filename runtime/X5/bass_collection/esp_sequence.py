"""Finite isolated ESP byte scheduler on the existing connection, never setup.

Parent remains the only serial reader/status/heartbeat/calibration owner. During
calibrated finite collection all scheduler writes are atomic ONE-byte K/B/O;
parent H/Q are also one-byte and cannot split them. Close joins the child before
parent S/release, so there is no competing late strike after Stop. No serial port
is opened, configured, reset or reconnected here, and no firmware is changed.
"""
import json
import multiprocessing as mp
from multiprocessing.reduction import DupFd
import os
import socket
import time


def worker(handle,requests,stop,heartbeat,allowed,sent,idle,ready,sender,parent_pid):
    import signal
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    fd=None;events=[];active=False
    def publish(row):
        try:sender.send(json.dumps(row).encode())
        except BlockingIOError:raise RuntimeError('Accessory telemetry queue full; stopping, not dropping command evidence')
    try:
        fd=handle.detach();ready.set()
        while not stop.is_set():
            now=time.monotonic()
            if os.getppid()!=parent_pid or now-heartbeat.value>.5:
                raise RuntimeError('Collection heartbeat lost; no further accessory strikes')
            if not allowed.value:raise RuntimeError('Collection serial controller is not ready/calibrated/active')
            if not events:
                try:events=json.loads(requests.recv(65536));active=True
                except BlockingIOError:pass
            if events and now>=events[0]['at']:
                event=events[0]
                # Check immediately before the actual nonblocking write, not
                # before waiting on a GUI-owned lock or a logging callback.
                now=time.monotonic()
                if now-event['at']>.020:
                    raise RuntimeError(f"Accessory collection deadline missed by {1000*(now-event['at']):.3f} ms; no catch-up")
                if stop.is_set() or not allowed.value:break
                byte={'K':b'K','B':b'B','O':b'O'}[event['command']]
                if os.write(fd,byte)!=1:raise RuntimeError('Short accessory serial write')
                actual=time.monotonic();events.pop(0);sent.value+=1
                publish(dict(kind='sent',event=event,sent_at=actual,lateness_s=actual-event['at']))
            if active and not events:idle.value=True;active=False
            stop.wait(.001)
    except Exception as exc:
        try:publish(dict(kind='error',error=str(exc)))
        except Exception:pass
    finally:
        if fd is not None:os.close(fd)  # duplicated handle only; NOT parent connection
        sender.close();requests.close()


class ESPSequence:
    def __init__(self,controller,log):
        if controller.fd is None or not controller.ready() or not controller.sequence_active or not controller.calibrated:
            raise RuntimeError('Finite collection requires the existing calibrated active serial connection')
        self.controller,self.log=controller,log;self._error=None;self.closed=False
        ctx=mp.get_context('spawn')
        self.requests,request_receiver=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.requests.setblocking(False);request_receiver.setblocking(False)
        self.stop_event=ctx.Event();self.ready_event=ctx.Event()
        self._heartbeat=ctx.Value('d',time.monotonic(),lock=False)
        self.allowed=ctx.Value('b',True,lock=False);self._sent=ctx.Value('i',0,lock=False)
        self._idle=ctx.Value('b',True,lock=False)
        self.receiver,sender=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.receiver.setblocking(False);sender.setblocking(False)
        self.process=ctx.Process(target=worker,args=(DupFd(controller.fd),request_receiver,self.stop_event,
            self._heartbeat,self.allowed,self._sent,self._idle,self.ready_event,sender,os.getpid()),name='bass-esp-schedule')
        self.created=time.monotonic()
        try:self.process.start()
        finally:sender.close();request_receiver.close()

    def drain(self):
        while True:
            try:row=json.loads(self.receiver.recv(65536))
            except BlockingIOError:break
            if row['kind']=='error':self._error=row['error']
            else:
                event=row['event'];command=event['command']
                if command in ('B','O'):
                    self.controller.motor2_closed=command=='B'
                    self.controller.next_beat_closes=command!='B'
                    self.controller.beat_count+=1
                self.log('accessory',event=event,sent_at=row['sent_at'],lateness_s=row['lateness_s'],
                         scheduler='isolated_existing_fd')
        if not self.closed and not self.process.is_alive() and self._error is None:
            self._error='Accessory scheduler exited unexpectedly; no further commands'
        if not self.ready_event.is_set() and time.monotonic()-self.created>3.:
            self._error='Accessory scheduler startup timeout; no commands'

    @property
    def ready(self):self.drain();return self.ready_event.is_set() and self._error is None
    @property
    def error(self):self.drain();return self._error
    @property
    def idle(self):self.drain();return bool(self._idle.value)
    @property
    def sent(self):self.drain();return self._sent.value
    @property
    def heartbeat(self):return self._heartbeat.value
    @heartbeat.setter
    def heartbeat(self,value):
        self._heartbeat.value=value
        self.allowed.value=bool(self.controller.ready() and self.controller.sequence_active and self.controller.calibrated)
        self.drain()

    def submit(self,events):
        if not self.ready or not self.idle or self.error or self.stop_event.is_set():
            raise RuntimeError('Accessory schedule is not idle/ready')
        if not events or len(events)>64 or any(e.get('command') not in ('K','B','O') for e in events):
            raise ValueError('Only 1..64 finite calibrated K/B/O events are permitted')
        import math
        if any(not math.isfinite(e['at']) for e in events) or any(b['at']<a['at'] for a,b in zip(events,events[1:])):
            raise ValueError('Invalid finite accessory deadlines')
        payload=json.dumps(list(events),allow_nan=False).encode()
        if len(payload)>65536:raise ValueError('Accessory schedule message too large')
        self._idle.value=False
        try:
            if self.requests.send(payload)!=len(payload):raise RuntimeError('Incomplete accessory schedule handoff')
        except Exception:
            self._idle.value=True;raise

    def close(self):
        if self.closed:return
        self.stop_event.set();self.process.join(.5)
        if self.process.is_alive():raise RuntimeError('Accessory scheduler did not stop; no parent connection close yet')
        self.closed=True;self.drain();self.receiver.close();self.requests.close()
