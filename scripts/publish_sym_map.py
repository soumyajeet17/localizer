#!/usr/bin/env python3
"""publish_sym_map.py — publishes the symmetric 4-room map.
Run: python3 research_work/publish_sym_map.py
"""
import os, sys

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], os.path.join(_DIR, "map", "map.yaml")]

from publish_map import main
main()
