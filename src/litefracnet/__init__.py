"""LiteFracNet re-implementation (Chen, Wang & Lu 2026). Call register() before building the model from YAML."""
from __future__ import annotations

import inspect

from . import modules

_DONE = False


def register() -> None:
    """Teach Ultralytics' YAML parser (8.4.220) the LiteFracNet modules.

    parse_model keeps its module lists inside the function, so its source is patched in four exact places and
    re-executed in ultralytics.nn.tasks; every replacement is checked, so another Ultralytics version fails loudly.
    """
    global _DONE
    if _DONE:
        return
    from ultralytics.nn import tasks

    for name in ("C3CFormer", "C2Mona", "SPDConv", "CSPOmniKernel", "MFM", "FEDHead"):
        setattr(tasks, name, getattr(modules, name))
    src = inspect.getsource(tasks.parse_model)
    edits = [
        ("            A2C2f,\n        }\n    )\n    repeat_modules",
         "            A2C2f,\n            C3CFormer,\n            C2Mona,\n            SPDConv,\n        }\n    )\n"
         "    repeat_modules"),
        ("            A2C2f,\n        }\n    )\n    for i,",
         "            A2C2f,\n            C3CFormer,\n            C2Mona,\n        }\n    )\n    for i,"),
        ("        elif m is AIFI:",
         "        elif m is MFM:\n"
         "            c2 = make_divisible(min(args[0], max_channels) * width, 8)\n"
         "            args = [[ch[x] for x in f], c2, *args[1:]]\n"
         "        elif m is CSPOmniKernel:\n"
         "            c2 = ch[f]\n"
         "            args = [c2, *args]\n"
         "        elif m is AIFI:"),
        ("                Detect,\n                WorldDetect,", "                Detect,\n                FEDHead,\n                WorldDetect,"),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError("Ultralytics parse_model differs from 8.4.220; LiteFracNet registration stopped")
        src = src.replace(old, new)
    exec(compile(src, tasks.__file__, "exec"), tasks.__dict__)
    _DONE = True
