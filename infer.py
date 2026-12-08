# E:\VanGogh-1\infer.py
"""
VanGogh-1 CLI Inference Script
Asimov Super Intelligence Labs (Apache-2.0 License)

Usage:
    python infer.py input.png output.svg [--canvas 1024] [--temp 0.0] [--max-tokens 4096] [--profile cpu]
"""

import argparse
from pathlib import Path
from PIL import Image
from vangogh_engine import VanGogh1Engine


def main():
    parser = argparse.ArgumentParser(description="VanGogh-1 Visual Autoregressive SVG Generator")
    parser.add_argument("input_image", type=Path, help="Path to input raster image (PNG, JPG, WebP)")
    parser.add_argument("output_svg", type=Path, nargs="?", default=Path("output.svg"), help="Output SVG path")
    parser.add_argument("--canvas", type=int, default=1024, choices=[1024, 2048], help="Canvas resolution (1024 or 2048)")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 for CAD/logos, 0.5-0.8 for photos)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Maximum generated tokens")
    parser.add_argument("--profile", type=str, default="cpu", choices=["cpu", "ultra_low_vram", "balanced"], help="Execution memory profile")
    args = parser.parse_args()

    engine = VanGogh1Engine(memory_profile=args.profile)
    engine.load()

    with Image.open(args.input_image) as img:
        for ev in engine.generate_svg_stream(
            img,
            canvas_size=args.canvas,
            temperature=args.temp,
            max_new_tokens=args.max_tokens,
        ):
            if ev["type"] == "status":
                print(f"[VanGogh-1] {ev['message']}", flush=True)
            elif ev["type"] == "done":
                svg_text = ev["svg"] or ev["raw"]
                args.output_svg.parent.mkdir(parents=True, exist_ok=True)
                args.output_svg.write_text(svg_text, encoding="utf-8")
                dec_s = max(0.01, ev["elapsed_s"] - ev["vision_s"])
                print(
                    f"[VanGogh-1] Complete in {ev['elapsed_s']}s (vision {ev['vision_s']}s) | "
                    f"{ev['tokens']} tokens ({ev['tokens']/dec_s:.2f} tok/s) | "
                    f"valid_xml={ev['valid_xml']} | saved -> {args.output_svg}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
