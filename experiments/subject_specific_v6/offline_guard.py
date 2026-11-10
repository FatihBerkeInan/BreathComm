"""Fail closed if evaluation dependencies attempt network access.

Standard library and NumPy local OS/hardware subprocess queries remain allowed.
"""
import sys
import platform

# SciPy asks for the OS version on import. Populate this standard-library cache
# before evaluation; on Windows this calls only `ver`.
platform.uname()


def deny_external_activity(event,args):
    if event in {'socket.connect','socket.connect_ex','socket.getaddrinfo','urllib.Request'}:
        raise RuntimeError('Offline evaluation blocked external activity: '+event)


sys.addaudithook(deny_external_activity)
