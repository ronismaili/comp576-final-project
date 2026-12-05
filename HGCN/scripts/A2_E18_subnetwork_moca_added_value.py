"""Run E18. Use the shared runner for all stages and live status."""
import sys
from A2_E15_18_subnetwork_studies import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("E18")
    main()
