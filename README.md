# Data Science Project Environment

This folder contains a complete data science environment with essential libraries, Jupyter notebook support, and Python version management via pyenv.

## Project Structure

```
datascience/
├── venv/                    # Virtual environment
├── notebooks/               # Jupyter notebooks
├── data/                    # Datasets
├── src/                     # Python scripts
├── .python-version          # Python version pin (managed by pyenv)
├── requirements.txt         # Package dependencies
└── README.md               # This file
```

## Setup

This environment uses:
- **Python 3.12.7** (managed by pyenv)
- **Virtual environment** for package isolation
- **Jupyter** for interactive notebooks

### Initial Setup (Already Completed)

1. Python version management via `pyenv`
2. Virtual environment created
3. Essential data science libraries installed
4. Jupyter kernel registered

## Usage

### Activating the Virtual Environment

```bash
cd /Users/wisse/dev/datascience
source venv/bin/activate
```

When you `cd` into this directory, `pyenv` will automatically use Python 3.12.7 (as specified in `.python-version`).

### Starting Jupyter

Once the virtual environment is activated:

```bash
# Start Jupyter Notebook
jupyter notebook

# Or start JupyterLab (recommended)
jupyter lab
```

The Jupyter kernel "Python (DataScience)" will be available in your notebooks, using this virtual environment.

### Installing Additional Packages

```bash
source venv/bin/activate
pip install <package-name>
pip freeze > requirements.txt  # Update requirements file
```

## Installed Libraries

### Core Data Science
- **numpy** - Numerical computing
- **pandas** - Data manipulation and analysis
- **scipy** - Scientific computing

### Visualization
- **matplotlib** - Plotting library
- **seaborn** - Statistical visualization
- **plotly** - Interactive plots

### Machine Learning
- **scikit-learn** - Machine learning algorithms

### Statistical Analysis
- **statsmodels** - Statistical modeling

### Notebooks
- **jupyter** - Jupyter notebook and lab
- **ipykernel** - Jupyter kernel support

## Python Version Management

This project uses `pyenv` for Python version management. The `.python-version` file ensures that Python 3.12.7 is automatically used when you're in this directory.

### Useful pyenv Commands

```bash
# List installed Python versions
pyenv versions

# See current Python version
pyenv version

# Install a new Python version
pyenv install 3.11.9

# Set Python version for this project (already done)
pyenv local 3.12.7

# Set global Python version
pyenv global 3.12.7
```

## Recreating the Environment

If you need to recreate this environment on another machine:

```bash
# Install pyenv and Python 3.12.7 (if not already installed)
pyenv install 3.12.7

# Navigate to project directory
cd /Users/wisse/dev/datascience

# Set local Python version
pyenv local 3.12.7

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install all packages
pip install -r requirements.txt

# Register Jupyter kernel
python -m ipykernel install --user --name=datascience --display-name="Python (DataScience)"
```

## Notes

- The virtual environment must be activated before installing packages or running Python scripts
- Jupyter notebooks can use the "Python (DataScience)" kernel without manually activating the venv
- All packages are isolated in the virtual environment, keeping your system Python clean
- The `requirements.txt` file contains all installed packages with their versions for reproducibility

