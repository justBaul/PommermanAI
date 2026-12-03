import sys

from setuptools import find_packages, setup

CURRENT_PYTHON = sys.version_info[:2]
MIN_PYTHON = (3, 10)

if CURRENT_PYTHON < MIN_PYTHON:
    sys.stderr.write("""
        ============================
        Unsupported Python Version
        ============================
        
        Python {}.{} is unsupported. Please use a version newer than Python {}.{}.
    """.format(*CURRENT_PYTHON, *MIN_PYTHON))
    sys.exit(1)

with open('requirements.txt', 'r') as f:
    install_requires = f.readlines()

with open('VERSION') as f:
    VERSION = f.read().strip()

files = ["resources/*", "resources_unicorn_style/*"]

setup(name='pommerman',
      version=VERSION,
      description='PlayGround: AI Research into Multi-Agent Learning',
      url='https://www.pommerman.com',
      author='Pommerman',
      author_email='support@pommerman.com',
      license='Apache 2.0',
      classifiers=[
          'Programming Language :: Python :: 3.10',
          'Programming Language :: Python :: 3.11',
          'Programming Language :: Python :: 3.12',
      ],
      packages=find_packages(),
      package_data = {'pommerman' : files},
      install_requires=install_requires,
      entry_points={
        'console_scripts': [
            'pom_battle=pommerman.cli.run_battle:main',
            'pom_tf_battle=pommerman.cli.train_with_tensorforce:main',
            'ion_client=pommerman.network.client:init',
            'ion_server=pommerman.network.server:init'
        ],
      },
      zip_safe=False)
