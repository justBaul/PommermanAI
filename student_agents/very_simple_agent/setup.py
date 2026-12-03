from setuptools import setup, find_packages

setup(
    name='very_simple_agent',
    version='1.0.0',
    packages=find_packages(),
    package_data={'very_simple_agent': ["resources/*"]},
    url='',
    license='',
    author='very_simple_agent',
    author_email='',
    description='Installation of the agent',
    zip_safe=True
)