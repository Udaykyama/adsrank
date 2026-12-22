import argparse
from .evaluate import latency_benchmark, run


def main():
    p = argparse.ArgumentParser(prog="adsrank")
    p.add_argument("command", choices=["eval", "latency"])
    p.add_argument("--impressions", type=int, default=3000)
    a = p.parse_args()
    if a.command == "eval":
        print(run(n_imps=a.impressions))
    else:
        for k, v in latency_benchmark().items():
            print(f"{k}: {v:.3f}")


if __name__ == "__main__":
    main()
