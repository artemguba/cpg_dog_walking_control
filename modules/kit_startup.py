"""Start Kit before legacy CPG configs can import standalone OpenUSD bindings.

The modern Lab launch_simulation context reuses Kit when it is already running.
This module itself imports only the standard library.
"""
import argparse
from contextlib import contextmanager
import inspect
import os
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


def headless_environment(environment=None):
    """Use offscreen rendering without inheriting an SSH/desktop display connection.

    Return a copy: other terminals, the desktop and installed GPU drivers are
    untouched. Preserve CUDA, Vulkan and library settings for diagnosis.
    """
    result = dict(os.environ if environment is None else environment)
    result.pop("DISPLAY", None)
    result.pop("WAYLAND_DISPLAY", None)
    result.update(HEADLESS="1", LIVESTREAM="0", XR="0")
    return result


@contextmanager
def kit_first(argv, *, force_headless=False):
    """Own one Kit lifetime, optionally isolating it from the desktop display."""
    keys = ("DISPLAY", "WAYLAND_DISPLAY", "HEADLESS", "LIVESTREAM", "XR")
    previous = {key: os.environ.get(key) for key in keys}
    if force_headless:
        prepared = headless_environment()
        for key in keys:
            if key in prepared:
                os.environ[key] = prepared[key]
            else:
                os.environ.pop(key, None)
    try:
        with _kit_first(argv, force_headless=force_headless) as launcher:
            yield launcher
    finally:
        if force_headless:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


@contextmanager
def _kit_first(argv, *, force_headless):
    """Own one Kit lifetime; task/config imports must happen inside the context."""
    if "--help" in argv or "-h" in argv:
        yield None
        return

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    # Owned by this wrapper, like --video in the stock RL launchers. Register
    # it before AppLauncher validates custom arguments (also avoids its empty-parser warning).
    parser.add_argument("--video", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    for flag in ("--distributed",):
        if flag not in parser._option_string_actions:
            parser.add_argument(flag, action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.video:
        args.enable_cameras = True
    if force_headless:
        # Set the constructor values directly; do not rely only on --viz none
        # or use the deprecated --headless CLI alias. A video needs both the
        # camera extensions and the perspective viewport rendering pipeline.
        args.headless = True
        args.headless_explicit = False
        args.livestream = 0
        print("[CPG] Offscreen Kit: headless=True livestream=0 DISPLAY=<unset> "
              f"WAYLAND_DISPLAY=<unset> cameras={args.enable_cameras} video={args.video}", flush=True)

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
