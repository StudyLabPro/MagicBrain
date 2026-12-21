"""Optional native vote counter for Python wheels."""

import os
import platform
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class VoteBuild(build_ext):
    def build_extensions(self):
        if self.compiler.compiler_type == "unix":
            self.compiler.src_extensions = [*self.compiler.src_extensions, ".S"]
        super().build_extensions()


mode = os.environ.get("MAGICBRAIN_NATIVE", "auto")
if mode not in {"auto", "required", "off", "c"}:
    raise ValueError("MAGICBRAIN_NATIVE must be auto, required, off or c")

sources = ["magicbrain/native/votes.c"]
macros = []
if (
    mode != "c"
    and sys.platform.startswith("linux")
    and platform.machine() in {"x86_64", "amd64"}
    and sysconfig.get_config_var("SIZEOF_VOID_P") == 8
):
    sources.append("magicbrain/native/nr_vote_surplus64.S")
    macros.append(("NR_VOTE_ASM", "1"))

setup(
    cmdclass={"build_ext": VoteBuild},
    ext_modules=[]
    if mode == "off"
    else [
        Extension(
            "magicbrain._votes",
            sources=sources,
            define_macros=macros,
            optional=mode == "auto",
        )
    ],
)
