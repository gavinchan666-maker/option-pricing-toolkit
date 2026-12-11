"""
Run everything in one go:

    python run_all.py            download a fresh snapshot, then draw all charts (output/)
    python run_all.py --offline  redraw from the newest saved snapshot, no internet
    python run_all.py --demo     use made-up data instead, no internet (examples/)
"""
import sys

from optionkit import analysis, data, demo, malaysia
from optionkit.analysis import latest_snapshot

if __name__ == "__main__":
    if "--demo" in sys.argv:
        snapshot = demo.main()
    elif "--offline" in sys.argv:
        snapshot = latest_snapshot()
    else:
        snapshot = data.main()
    print()
    analysis.main(snapshot)
    print()
    malaysia.main(snapshot)
    print("\nDone.")
