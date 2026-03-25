#!/usr/bin/env python3
"""
Client for communicating with the adversary server over a Unix domain socket.
Import this wherever AdversaryAgent needs a socket-backed generation backend.
"""

import json
import socket
import logging
from typing import List

logger = logging.getLogger(__name__)


class AdversaryClient:
    def __init__(self, socket_file: str, timeout: int = 300):
        """
        Args:
            socket_file: path to Unix domain socket file created by adversary_server.py
            timeout:     seconds to wait for a response before giving up
        """
        self.socket_file = socket_file
        self.timeout = timeout

    def generate(self, messages: List[dict], max_new_tokens: int) -> str:
        """
        Send a messages list to the adversary server and return the generated text.

        Opens a fresh socket per request. On any error: logs a warning and
        returns "" — never raises an exception.

        Args:
            messages:       list of {"role": ..., "content": ...} dicts
            max_new_tokens: maximum number of tokens to generate

        Returns:
            Generated text string, or "" on failure.
        """
        request = json.dumps({"messages": messages, "max_new_tokens": max_new_tokens}) + "\n"
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.connect(self.socket_file)
            s.sendall(request.encode("utf-8"))

            response = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                response += chunk
                if response.endswith(b"\n"):
                    break
            s.close()

            result = json.loads(response.decode("utf-8").strip())
            if "error" in result:
                logger.warning(f"AdversaryClient.generate: server returned error: {result['error']}")
            return result.get("text", "")

        except Exception as e:
            logger.warning(f"AdversaryClient.generate failed: {e}")
            return ""

    def ping(self) -> bool:
        """
        Send a minimal request to verify the server is reachable.
        Returns True if the server responds, False otherwise.
        """
        try:
            text = self.generate(
                messages=[{"role": "user", "content": "ping"}],
                max_new_tokens=4,
            )
            logger.info(f"AdversaryClient ping successful. Response snippet: {text[:40]!r}")
            return True
        except Exception as e:
            logger.error(f"AdversaryClient ping failed: {e}")
            return False
