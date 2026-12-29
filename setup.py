from setuptools import setup, find_packages

setup(
    name="voxbind",
    author="Pedro O. Pinheiro",
    version="0.1",
    install_requires=["gdown>=5.2,<6", "pypdf==6.15.0"],
    extras_require={
        "paper": ["pdfplumber==0.11.9"],
        "viewers": ["ipywidgets>=8,<9", "plotly>=6,<7", "anywidget>=0.9,<1"],
    },
    packages=find_packages(include=["voxbind", "voxbind.*", "dataset", "dataset.*",
                                    "pretrain", "pretrain.*"]),
)
