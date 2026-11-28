from setuptools import find_packages, setup

setup(
    name="flashrag",
    version="0.1.4dev0",
    packages=find_packages(include=["flashrag", "flashrag.*"]),
    include_package_data=True,
    package_data={"flashrag": ["config/*.yaml"], "": ["*.yaml"]},
    install_requires=[],
    python_requires=">=3.9",
)