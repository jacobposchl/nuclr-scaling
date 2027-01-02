"""Measure held-out SST/VIP covariance along readouts and in shared subspaces."""

from src.artifacts.extraction_archive import analysis_config


def main():
    config = analysis_config(__doc__)
    from src.artifacts.cell_covariance_epochs import analyze
    analyze(config)


if __name__ == "__main__":
    main()
