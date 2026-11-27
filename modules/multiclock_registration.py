"""Lazy registration callback used by the installed Isaac Lab launchers."""
import sys

def register_callback(*args,**kwargs):
    from cpg.tasks.cpg.register_multiclock import register_multiclock_tasks
    register_multiclock_tasks()
    return sys.argv[1:]
