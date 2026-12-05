"""Run E14. Use the shared runner for all stages and live status."""
import sys
from A2_E12_14_prediction_studies import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("E14")
    main()
