"""Export a trained YOLO .pt file to NCNN for the Raspberry Pi."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="path to the .pt file")
    parser.add_argument("--imgsz", type=int, default=320)
    args = parser.parse_args()

    from ultralytics import YOLO

    out = YOLO(args.weights).export(format="ncnn", imgsz=args.imgsz)
    print(f"exported: {out}")


if __name__ == "__main__":
    main()
