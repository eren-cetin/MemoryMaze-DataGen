"""Where to point a browser at a UI server, and how to tunnel to it.

Kept free of the rollout stack (torch, cvxpy) so any UI server can import it just to
print a URL.
"""

import getpass
import logging
import socket

log = logging.getLogger(__name__)

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _log_access(host: str, port: int, title: str = "Memory Maze UI") -> None:
    """Log the UI's URL, plus the SSH tunnel to reach it from another machine.

    The server usually runs where the GPU is -- a cluster compute node -- while
    the browser is on a laptop, so the URL alone is not enough to open it. This
    prints the exact tunnel command with this host and port already filled in.

    Which command depends on the bind address: on loopback the server is
    reachable only from this machine, so the tunnel has to terminate on its own
    loopback (and needs a jump host if the node sits behind a login node); bound
    wider, a login node can reach it directly and forwards to this host by name.

    Args:
        host: The bind address the server was started on.
        port: The bound port.
        title: Which UI this is, for the banner line.
    """
    fqdn = socket.getfqdn()
    user = getpass.getuser()
    shown = fqdn if host == "0.0.0.0" else host  # 0.0.0.0 is not a browsable URL
    log.info("%s -> http://%s:%d", title, shown, port)

    if fqdn in _LOOPBACK or fqdn.startswith("127."):
        return  # no name to tunnel to; assume the browser is on this machine

    log.info("on %s -- if your browser is elsewhere, open an SSH tunnel:", fqdn)
    if host in _LOOPBACK:
        log.info("\tssh -N -L %d:127.0.0.1:%d %s@%s", port, port, user, fqdn)
        log.info("\tbehind a login node, add:\t-J %s@<login-host>", user)
    else:
        log.info("\tssh -N -L %d:%s:%d %s@<login-host>", port, fqdn, port, user)

    log.info("\tthen browse to:\thttp://127.0.0.1:%d", port)
