"""AURA 2 - real-time GPU camera FX studio.

    python main.py                   # start (auto-picks your webcam)
    python main.py --mode stardust   # start in a specific effect
    python main.py --cam 1           # force a camera index
    python main.py --demo 12         # auto-tour through every effect, 12 s each
    python main.py --selftest        # render every effect offscreen with synthetic input (no camera)
    python main.py --classic         # the original CPU version (AURA 1)
"""
import argparse
import os
import sys


def quiet_native_logs():
    """MediaPipe/LiteRT log heavily from C++ straight to fd 2. Keep Python's stderr, silence the native noise."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        sys.stderr.flush()
        keep = os.dup(2)
        sys.stderr = os.fdopen(keep, "w", buffering=1, encoding="utf-8", errors="replace")
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    except OSError:
        pass


def main():
    p = argparse.ArgumentParser(description="AURA 2 - real-time GPU camera FX studio")
    p.add_argument("--cam", type=int, default=None, help="camera index (default: auto-detect)")
    p.add_argument("--mode", type=str, default=None,
                   help="start effect: smoke, horizon, surge, stardust, sorcerer, storm, glass, chrono "
                        "(classic: arcane, storm, canvas, echo, rain, holo, face, warp, bubbles)")
    p.add_argument("--selftest", action="store_true", help="render all effects offscreen with synthetic input")
    p.add_argument("--benchmark", type=float, default=0, help="quit after N seconds and print FPS")
    p.add_argument("--demo", type=float, default=0, help="auto-tour: switch to the next effect every N seconds")
    p.add_argument("--classic", action="store_true", help="run the original CPU version (AURA 1)")
    p.add_argument("--hd", action="store_true", help="classic only: track at 1280x720 (needs a fast CPU)")
    p.add_argument("--verbose", action="store_true", help="show MediaPipe's native logs")
    args = p.parse_args()
    if not args.verbose:
        quiet_native_logs()

    if args.classic:
        if args.selftest:
            from studio.selftest import run
            run(*((1280, 720) if args.hd else (960, 540)))
            return 0
        from studio.app import App
        try:
            App(args).run()
        except RuntimeError as e:
            print(f"[aura] {e}")
            return 1
        return 0

    if args.selftest:
        from aura.selftest import run
        run()
        return 0

    try:
        from aura.app import App
    except ImportError as e:
        print(f"[aura] {e}")
        print("[aura] AURA 2 needs:  pip install moderngl glfw   (or run with --classic)")
        return 1
    try:
        App(args).run()
    except SystemExit:
        pass
    except RuntimeError as e:
        print(f"[aura] {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
