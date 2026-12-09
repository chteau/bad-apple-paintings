"""A shared HTTP session that identifies the project and backs off politely."""
import time

import requests

from .config import USER_AGENT

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def get(url, retries=4, timeout=60, **kwargs):
    """GET with retries: waits longer after each failure, much longer when rate-limited (HTTP 429).

    Returns the last response, or None if every attempt failed at the network level.
    """
    response = None
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=timeout, **kwargs)
        except requests.RequestException:
            response = None
        else:
            if response.status_code in (200, 403, 404):
                return response
        time.sleep(30 * (attempt + 1) if response is not None and response.status_code == 429 else 2 ** attempt)
    return response
