Installation
============

Installing from PyPI
----------------------

Lale is easy to install. Assuming you already have a Python 3.11+
environment, all you need is the following:

.. code:: Bash

    pip install lale

This will install the **Lale Core** setup target, which includes many
operators, pipelines, and search space generation targeting hyperopt
and scikit-learn's GridSearchCV.  It has a smaller set of dependencies
than the **Lale Full** setup target, which also includes support for
loading OpenML datasets in ARFF format, additional operators
(for example, based on XGBoost, LightGBM, and PyTorch), and fairness
toolkits. You can install it as follows:

.. code:: Bash

    pip install "lale[full]"

Now you should be ready to start using Lale, for instance, in a
Jupyter notebook.

Installing from Source
----------------------

As an alternative to installing Lale from PyPI, you can also first
clone the repository from GitHub and then install Lale from your
local clone. For the **Lale Core** setup target:

.. code:: Bash

    git clone https://github.com/IBM/lale.git
    cd lale
    pip install .

For the **Lale Full** and **Lale Test** setup targets:

.. code:: Bash

    pip install ".[full,test]"

Now, you are ready to run some tests. For a quick check, do the
following in the ``lale`` directory:

.. code:: Bash

    pytest test/test_core_classifiers.py -k TestLogisticRegression

All of the selected tests should pass.


Setting up the Environment
--------------------------

Lale requires Python 3.11 or newer. We recommend installing it in a
virtual environment. Lale itself is pure Python and works on Linux,
macOS, and Windows.

For some of its functionality, Lale relies on `Graphviz`_, which is
a system package (not just a Python package). It is needed to
visualize pipelines, for instance, with ``pipeline.visualize()``.
Depending on your operating system, see the appropriate section below.

.. _`Graphviz`: https://graphviz.org/download/

On Linux
~~~~~~~~

On Ubuntu or Debian, install Graphviz and Python with its
virtual environment support:

.. code:: Bash

    sudo apt update
    sudo apt install graphviz python3 python3-venv

Then create and activate a virtual environment, and continue with the
`Installation`_ instructions at the top of this file:

.. code:: Bash

    python3 -m venv ~/lale-venv
    source ~/lale-venv/bin/activate

Make sure that ``python3 --version`` reports Python 3.11 or newer.
If your distribution ships an older Python, install a newer one, for
instance with `uv <https://docs.astral.sh/uv/>`_
(``uv venv --python 3.12 ~/lale-venv``).

On macOS
~~~~~~~~

Assuming you already have a Python 3.11+ virtual environment,
install Graphviz using `Homebrew <https://brew.sh/>`_ before you
install Lale:

.. code:: Bash

    brew install graphviz

On Windows
~~~~~~~~~~

You can install Python 3.11+ and `Graphviz`_ natively, and then
continue with the `Installation`_ instructions at the top of this file.
Alternatively, you can enable the Windows Subsystem for Linux (WSL)
and continue with the instructions in section `On Linux`_.

Optional: SMAC
~~~~~~~~~~~~~~

The optional ``lale.lib.lale.SMAC`` optimizer requires the ``smac``
package, which is not installed by ``lale[full]``. It only works with
older versions of SMAC (``pip install "smac<=0.10.0"``), which depend on
``pyrfr`` and need a C++ compiler (``g++``) and ``swig`` to build, and
which may not build with recent compilers or Python versions.

These older versions of SMAC also require an old version of
``pynisher``, a package that SMAC uses to limit the resources of its
runs. SMAC declares only ``pynisher>=0.4.1``, so pip installs the
latest ``pynisher``. That release (1.0 or newer) removed
the ``enforce_limits`` function that SMAC calls, so install a
pre-1.0 version, such as ``pynisher==0.6.4``, together with SMAC:

.. code:: Bash

    pip install "smac<=0.10.0" "pynisher<1"
