"""Start Kit before legacy CPG configs can import standalone OpenUSD bindings.

The modern Lab launch_simulation context reuses Kit when it is already running.
This module itself imports only the standard library.
"""
import argparse
from contextlib import contextmanager
import inspect
import sys
import traceback


def is_cpg_task(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task", default="")
    args, _ = parser.parse_known_args(argv)
    return args.task.startswith(("Izh-CPG-", "MultiClock-CPG-"))


def close_kit(app, error=None):
    """Keep Python errors visible even when Kit's fast shutdown exits Python."""
    code = 0
    if isinstance(error, SystemExit):
        code = error.code if isinstance(error.code, int) else int(error.code is not None)
    elif error is not None:
        code = 1
    if code:
        traceback.print_exception(type(error), error, error.__traceback__)
    sys.stdout.flush()
    sys.stderr.flush()
    if "exit_code" in inspect.signature(app.close).parameters:
        app.close(exit_code=code)
    else:
        # Older Isaac Sim close() always exits with zero under fast shutdown.
        # On an error let close() return so the original exception propagates.
        if code:
            app.config["fast_shutdown"] = False
            app.set_setting("/app/fastShutdown", False)
        app.close()


@contextmanager
def kit_first(argv):
    """Own one Kit lifetime; task/config imports must happen inside the context."""
    if "--help" in argv or "-h" in argv:
        yield None
        return

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    AppLauncher.add_app_launcher_args(parser)
    for flag in ("--video", "--distributed"):
        if flag not in parser._option_string_actions:
            parser.add_argument(flag, action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.video:
        args.enable_cameras = True

    loaded = [name for name in sys.modules if name == "pxr" or name.startswith("pxr.")]
    if loaded:
        raise RuntimeError(
            "OpenUSD was imported before kit_first: " + ", ".join(loaded[:8])
            + ". Start a fresh Python process and enter kit_first before loading task configs."
        )

    print("[CPG] Starting Kit before task configuration", flush=True)
    # AppLauncher edits sys.argv while adding/removing Kit arguments. The RL
    # launcher has not parsed its own CLI yet, so retain every original token.
    original_argv = sys.argv[:]
    try:
        launcher = AppLauncher(args)
    finally:
        sys.argv = original_argv
    print("[CPG] KIT_READY_BEFORE_TASK_CONFIG", flush=True)
    try:
        yield launcher
    finally:
        close_kit(launcher.app, sys.exc_info()[1])
