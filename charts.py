
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


def chart_city_bar(tickets):
    closed = tickets.loc[
        tickets["resolution_hours"].notna()
        & tickets["city"].isin(METRO_CITIES)
    ]

    city_means = (
        closed.groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        f"Average Resolution Time by City (max {city_means.max():.1f} hours)"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    values = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30,
        edgecolor="black"
    )

    ax.set_title(
        f"Resolution Hours Distribution (n={len(values)})"
    )
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Number of Tickets")

    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric_features = features.select_dtypes(
        include="number"
    )

    correlation = numeric_features.corr()

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title(
        f"Subscriber Feature Correlations ({len(correlation.columns)} features)"
    )

    fig.tight_layout()
    return fig
