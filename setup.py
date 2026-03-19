from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fa_moe_megakernel",
    ext_modules=[
        CUDAExtension(
            name="fa_moe_megakernel",
            sources=["src/bindings.cpp", "src/fa_moe_megakernel.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "--use_fast_math", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
