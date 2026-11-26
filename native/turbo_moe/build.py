"""Build the single-primitive C++/Metal MegaMoESConvOp extension."""

import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import mlx


def main():
    source = Path(__file__).resolve().parent
    root = source.parents[1]
    build = root / ".build" / "turbo-moe"
    # Reuse pinned nanobind from fixed-grid build!
    deps = root / ".build" / "fixed-grid" / "python"
    build.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(deps))
    nb_dir = subprocess.check_output(
        [sys.executable, "-m", "nanobind", "--cmake_dir"], env=env, text=True
    ).strip()
    mlx_dir = Path(next(iter(mlx.__path__))) / "share" / "cmake" / "MLX"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nb_dir}",
            f"-DMLX_DIR={mlx_dir}",
        ],
        env=env,
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--parallel", "4"], env=env, check=True)
    name = "_inkling_turbo_moe" + sysconfig.get_config_var("EXT_SUFFIX")
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        destination = Path(temporary) / name
        shutil.copy2(build / name, destination)
        destination.replace(root / name)
    print(root / name)


if __name__ == "__main__":
    main()
