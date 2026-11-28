from setuptools import find_packages, setup

setup(
    name="tevatron",
    version="0.0.1",
    packages=find_packages("src"),
    package_dir={"": "src"},
    url="https://github.com/LouisDo2108/TMRL",
    license="Apache 2.0",
    author="Tuan-Luc Huynh",
    description="TMRL: Efficient Temporal-aware Matryoshka Adaptation for Temporal Information Retrieval (built on Tevatron).",
    python_requires=">=3.10",
    install_requires=[
        "transformers>=4.10.0",
        "datasets>=1.1.3",
    ],
)
