"""Runs an empty server in its own process until its standard input is closed, and prints its address"""

import sys

from qcfractal.snowflake import FractalSnowflake

if __name__ == "__main__":
    with FractalSnowflake(compute_workers=0) as server:
        print(server.get_uri(), flush=True)
        sys.stdin.read()
