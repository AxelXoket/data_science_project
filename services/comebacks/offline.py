"""Limit local tests to their own sockets, including Windows asyncio socket pairs."""

import ipaddress
import os
import sys
from weakref import WeakSet

_local = WeakSet()


def guard(event, args):
    if event == "socket.bind" and args[1][0] in ("127.0.0.1", "::1"):
        _local.add(args[0])
    if event == "socket.connect" and args[1][0] in ("127.0.0.1", "::1"):
        for server in list(_local):
            if server.fileno() != -1 and server.getsockname()[:2] == args[1][:2]:
                return
    if event in {"socket.connect", "socket.sendto", "socket.sendmsg"}:
        raise PermissionError(f"Blocked {event}")
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
        if args[0] not in (None, "localhost"):
            try:
                ipaddress.ip_address(args[0])
            except ValueError:
                raise PermissionError(f"Blocked {event}") from None


def install():
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "npm_config_registry", "PIP_INDEX_URL"):
        os.environ[key] = "http://127.0.0.1:1"
    os.environ["NO_PROXY"] = ""
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    sys.addaudithook(guard)
