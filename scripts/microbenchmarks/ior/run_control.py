"""Cooperative pause controls for an interactive or unattended reservation."""

import os
import select
import signal
import sys
import termios
import time


class PauseRequested(Exception):
    """Stop benchmarking and restore the reservation's original state."""


class RunControl:
    def __init__(self, cutoff=None):
        self.cutoff = cutoff
        self.reason = None
        self.fd = None
        self.terminal = None
        self.handlers = {}

    def __enter__(self):
        fd = sys.stdin.fileno()
        if os.isatty(fd) and os.tcgetpgrp(fd) == os.getpgrp():
            self.terminal = termios.tcgetattr(fd)
            settings = termios.tcgetattr(fd)
            # Disable XON/XOFF so Ctrl+Q reaches Python; retain Ctrl+C as SIGINT.
            settings[0] &= ~termios.IXON
            settings[3] &= ~(termios.ICANON | termios.ECHO)
            settings[6][termios.VMIN] = 1
            settings[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, settings)
            self.fd = fd
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.handlers[sig] = signal.signal(sig, self.request_signal)
        return self

    def __exit__(self, *_):
        try:
            if self.terminal is not None:
                termios.tcsetattr(self.fd, termios.TCSANOW, self.terminal)
        finally:
            for sig, handler in self.handlers.items():
                signal.signal(sig, handler)

    def request_signal(self, signum, _frame):
        if self.reason is None:
            self.reason = signal.Signals(signum).name

    def check(self):
        if self.reason is None and self.fd is not None and select.select([self.fd], [], [], 0)[0]:
            if b"\x11" in os.read(self.fd, 1024):
                self.reason = "Ctrl+Q"
        if self.reason is None and self.cutoff is not None and time.monotonic() >= self.cutoff:
            self.reason = "reservation deadline (cleanup window started)"
        if self.reason is not None:
            raise PauseRequested(self.reason)
