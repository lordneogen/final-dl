# Install signal handlers and expose a cooperative stop flag.
"""Cooperative process stop at a safe batch/optimizer boundary."""
import signal
from threading import Event

STOP = Event()

def install():
    def request(sig, frame):
        STOP.set()
    signal.signal(signal.SIGTERM, request)
    signal.signal(signal.SIGINT, request)

def requested():
    return STOP.is_set()
