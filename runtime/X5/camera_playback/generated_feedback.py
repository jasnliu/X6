"""Independent *state-query* clock for the physical generated GUI owner.

Never sends a position, mode, enable or disable. The same GUI sockets and
decoder still own receive, fault handling and the arm state. Buffered replies
are dated at kernel arrival, not when a busy Tk callback happens to drain them.
"""
import socket
import struct
import threading
import time

from safe_zone.encoder import request_frame
from .generated_can import TransmitError


class KernelReceive:
    """Linux SocketCAN timestamp adapter. All other socket operations are unchanged."""
    STAMP = getattr(socket, 'SO_TIMESTAMPNS', 35)
    TS = struct.Struct('@ll')  # Native Linux timespec on this 64-bit deployment.

    def __init__(self, sock):
        self.sock = sock
        self.rx_at = -float('inf')
        sock.setsockopt(socket.SOL_SOCKET, self.STAMP, 1)

    def __getattr__(self, name):
        return getattr(self.sock, name)

    def recv(self, size):
        frame, anc, flags, _ = self.sock.recvmsg(size, socket.CMSG_SPACE(self.TS.size))
        if flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
            raise RuntimeError('Truncated CAN feedback or receive timestamp')
        for level, kind, value in anc:
            if level == socket.SOL_SOCKET and kind == self.STAMP and len(value) == self.TS.size:
                sec, ns = self.TS.unpack(value)
                # Pair monotonic BEFORE realtime: preemption during conversion
                # can only make a frame look older, not artificially fresher.
                mono = time.monotonic_ns()
                age = time.time_ns() - (sec*1_000_000_000 + ns)
                if age < 0 or not 0 <= ns < 1_000_000_000:
                    raise RuntimeError('Invalid CAN kernel receive clock')
                self.rx_at = (mono-age) * 1e-9
                return frame
        raise RuntimeError('Missing CAN kernel receive timestamp')


class QueryPump:
    PERIOD = .004       # At most ONE request per bus per service tick.
    RESEND = .028       # Never flood one missing drive.
    RECENT = .022       # Active strike/path command replies need no extra query.

    def __init__(self, sockets, states, clock=time.monotonic):
        self.sockets = sockets
        self.states = states       # read-only here; only the parent decoder writes
        self.clock = clock
        self.frames = (None, *(request_frame(i) for i in range(1,9)))
        self.sent = {}
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.error = None
        self.thread = None
        self.last_service = -float('inf')

    def step(self):
        now = self.clock()
        if now-self.last_service < self.PERIOD-1e-6:
            return
        self.last_service = now
        for side, sock in self.sockets.items():
            due = []
            for i in range(1,9):
                k = (side,i)
                rx = self.states.get(k,(0,0,-float('inf')))[2]
                tx = self.sent.get(k,-float('inf'))
                if now-rx >= self.RECENT and now-tx >= self.RESEND-1e-6:
                    due.append((max(rx,tx),tx,i))
            if not due:
                continue
            i = min(due)[-1]
            try:
                if sock.send(self.frames[i]) != 16:
                    raise OSError('short CAN state-query send')
            except (OSError, RuntimeError) as exc:
                with self.lock:
                    if self.error is None:self.error=f'{side} J{i} encoder query CAN transmit failed: {exc}'
                continue
            self.sent[side,i] = self.clock()

    def _run(self):
        while not self.stop_event.is_set():
            self.step()
            # No catch-up bursts, no stale motor commands and no Tk callbacks.
            self.stop_event.wait(max(.0005,self.PERIOD-(self.clock()-self.last_service)))

    def start(self):
        self.thread = threading.Thread(target=self._run,name='x6-read-only-state-queries',daemon=True)
        self.thread.start()

    def check(self):
        if self.thread is not None and not self.thread.is_alive():
            raise TransmitError('Encoder state-query service stopped')
        with self.lock:
            error,self.error = self.error,None
        if error is not None:raise TransmitError(error)

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(.5)
            if self.thread.is_alive():raise RuntimeError('Encoder state-query service has not stopped')
