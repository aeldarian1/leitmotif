"""Modul za kvantitativnu i kvalitativnu evaluaciju sustava preporuka (Korak 5)."""

from src.evaluation.benchmark import (
    BENCHMARK_GENRES,
    QUALITATIVE_CASE_TITLES,
    run_ablation_benchmark,
    run_qualitative_case_studies,
    run_vocal_mode_evaluation,
    sample_stratified_books,
)
from src.evaluation.metrics import (
    compute_catalog_metrics,
    compute_intra_list_diversity,
    evaluate_single_recommendation,
)
from src.evaluation.plots import plot_ablation_comparison, plot_pareto_and_case_studies

__all__ = [
    "BENCHMARK_GENRES",
    "QUALITATIVE_CASE_TITLES",
    "sample_stratified_books",
    "run_ablation_benchmark",
    "run_vocal_mode_evaluation",
    "run_qualitative_case_studies",
    "compute_catalog_metrics",
    "compute_intra_list_diversity",
    "evaluate_single_recommendation",
    "plot_ablation_comparison",
    "plot_pareto_and_case_studies",
]
