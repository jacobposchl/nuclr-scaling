"""Inspect native 256-dimensional cell-type covariance and neuron sample size."""

from src.artifacts.extraction_archive import analysis_config


def main():
    config = analysis_config(__doc__)
    from src.artifacts.full_cell_covariance import analyze
    analyze(config)


if __name__ == "__main__":
    main()
