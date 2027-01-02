"""Tune cell-type logistic readouts using pretraining-animal validation only."""

from src.artifacts.extraction_archive import analysis_config


def main():
    config = analysis_config(__doc__)
    from src.artifacts.cell_logistic_tuning import analyze
    analyze(config)


if __name__ == "__main__":
    main()
