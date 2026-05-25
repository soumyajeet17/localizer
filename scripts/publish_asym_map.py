#!/usr/bin/env python3
"""publish_asym_map.py — publishes the asymmetric L-shaped room map.
Run: python3 research_work/publish_asym_map.py
"""
import os, sys

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], os.path.join(_DIR, "map_asymmetric", "map.yaml")]

from publish_map import main
main()
