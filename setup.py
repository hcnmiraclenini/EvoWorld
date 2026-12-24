from setuptools import find_packages, setup


setup(
    name="evoworld-unified-world-state",
    version="0.1.0",
    description="Frozen EvoWorld Lean inference and unified world-state facade",
    packages=find_packages(include=["evoworld_lean", "evoworld_lean.*"]),
    package_data={"evoworld_lean": ["datasets.json"]},
    entry_points={"console_scripts": ["evoworld-lean=evoworld_lean.__main__:main"]},
    python_requires=">=3.9",
    install_requires=["torch>=2.6,<3", "numpy>=1.26,<3", "pandas>=2.1,<4"],
)
