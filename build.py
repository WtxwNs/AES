import subprocess
import sysconfig
from pathlib import Path

import mujoco
import pybind11


if __name__ == "__main__":
    lib = Path(mujoco.__file__).parent
    dest = "driftlab/_physics" + sysconfig.get_config_var("EXT_SUFFIX")
    subprocess.run([
        "g++", "-O3", "-fvisibility=hidden", "-shared", "-std=c++17", "-fPIC", "-fopenmp",
        "-I" + sysconfig.get_paths()["include"], "-I" + pybind11.get_include(),
        "-I" + str(lib / "include"), "driftlab/physics.cpp",
        str(lib / f"libmujoco.so.{mujoco.__version__}"), f"-Wl,-rpath,{lib}", "-o", dest,
    ], check=True)
