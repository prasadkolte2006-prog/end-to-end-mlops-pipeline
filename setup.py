from setuptools import setup, find_packages
from typing import List

HYPHEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    """
    Read requirements.txt and return a list of dependencies.
    """
    with open(file_path, "r") as file:
        requirements = [
            line.strip()
            for line in file.readlines()
            if line.strip() and not line.startswith("#")
        ]

    if HYPHEN_E_DOT in requirements:
        requirements.remove(HYPHEN_E_DOT)

    return requirements


setup(
    name="mlops-project",
    version="0.1.0",
    author="Soham Nemade",
    author_email="nemadesoham21@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)