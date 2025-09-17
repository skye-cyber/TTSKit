import os
from setuptools import find_namespace_packages, setup


DESCRIPTION = "CLI toolkit for converting text to audio."
EXCLUDE_FROM_PACKAGES = ["build", "dist", "test", "src", "*~", "Train", 'kokoro*']


setup(
    name="ttskit",
    author="wambua",
    author_email="swskye17@gmail.com",
    version=open(os.path.abspath("version.txt")).read(),
    packages=find_namespace_packages(exclude=EXCLUDE_FROM_PACKAGES),
    description=DESCRIPTION,
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://pypi.org/project/ttskit/",

    entry_points={
        "console_scripts": [
            "ttskit=ttskit:main",
            "tts=ttskit:main",
        ],
    },

    python_requires=">=3.12",
    install_requires=[
        "setuptools",
        "wheel",
        "argparse",
        "phonemizer",
        "numpy",
        "torch",
        "rich",
        "pydub",
    ],

    include_package_data=True,

    package_data={
        'ttskit': ['voices/**', 'models/**', 'config.json'],
    },

    # include_dirs=['ttskit/voices', 'ttskit/models'],

    zip_safe=False,

    license="GNU v3",

    keywords=[
        "tts",
        "text to speech"
    ],

    classifiers=[
        "Environment :: Console",
        "Natural Language :: English",
        "Operating System :: OS Independent",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
)
