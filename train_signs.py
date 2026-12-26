"""Train the sign model from data/signs/samples.csv and print a report.

Run:  .venv\\Scripts\\python.exe train_signs.py
(You can also press t inside the app.)
"""
import sys

from core.sign_model import train


def main() -> int:
    try:
        report = train()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    print(f"Samples: {report['samples']}")
    for label in report["labels"]:
        print(f"  {label:<12} {report['counts'][label]:5d} samples, {report['takes'][label]} takes")
    if report["accuracy"] is None:
        print("Accuracy: not measured (needs at least 2 takes of every sign)")
    else:
        print(f"Accuracy on unseen takes: {report['accuracy']:.1%}")
    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    print(f"Saved {report['model_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
