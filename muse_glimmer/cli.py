import argparse
import json
from .context_1m import plan_context_window
from .server_bridge import LocalEndpointConfig, build_serve_plan
from .variants import VARIANTS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="muse-glimmer-desk",
        description="Meta Muse Glimmer 1.5 30B local desktop profile and 1M context utility",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show active local runtime plan")
    p_status.add_argument("--variant", default="metal-int4-text-vision", choices=sorted(VARIANTS))
    p_status.add_argument("--host", default="127.0.0.1")
    p_status.add_argument("--port", type=int, default=8080)

    p_budget = sub.add_parser("budget", help="Calculate 1M multimodal context budget")
    p_budget.add_argument("--prompt-tokens", type=int, default=32000)
    p_budget.add_argument("--images", type=int, default=4)
    p_budget.add_argument("--video-seconds", type=int, default=30)

    args = parser.parse_args(argv)
    if args.command == "status":
        plan = build_serve_plan(LocalEndpointConfig(host=args.host, port=args.port, variant=args.variant))
        print(json.dumps(plan, indent=2))
        return 0

    budget = plan_context_window(
        prompt_tokens=args.prompt_tokens,
        image_count=args.images,
        video_seconds=args.video_seconds,
    )
    print(json.dumps(budget.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
