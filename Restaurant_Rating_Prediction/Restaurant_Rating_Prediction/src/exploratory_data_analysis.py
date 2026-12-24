"""Charts that describe the dataset."""
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_preprocessing import PLOT_DIR, TARGET

sns.set_theme(style="whitegrid")


def save_plot(filename, title, xlabel, ylabel):
    """Label the current chart, save it and close it."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    plt.close()


def run_eda(raw, rated):
    """Create the eight EDA charts. `raw` includes unrated restaurants."""
    plt.figure(figsize=(9, 5))
    sns.histplot(raw[TARGET], bins=25)
    save_plot("01_rating_distribution.png",
              "Aggregate Rating Distribution (0 = Not rated)",
              "Aggregate rating", "Number of restaurants")

    plt.figure(figsize=(9, 6))
    cities = raw["City"].value_counts().head(15)
    sns.barplot(x=cities.values, y=cities.index)
    save_plot("02_restaurants_by_city.png", "Top 15 Cities by Restaurant Count",
              "Number of restaurants", "City")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=rated, x="Price range", y=TARGET)
    save_plot("03_rating_by_price_range.png", "Ratings by Price Range (rated only)",
              "Price range (1 = cheapest)", "Aggregate rating")

    plt.figure(figsize=(9, 5))
    sns.scatterplot(data=rated, x="Votes", y=TARGET, alpha=0.3, s=15)
    plt.xscale("log")
    save_plot("04_votes_vs_rating.png", "Votes versus Rating (rated only)",
              "Votes (log scale)", "Aggregate rating")

    # Currencies differ, so cost is compared for one currency only.
    currency = rated["Currency"].mode()[0]
    local = rated[(rated["Currency"] == currency) & (rated["Average Cost for two"] > 0)]
    plt.figure(figsize=(9, 5))
    sns.scatterplot(data=local, x="Average Cost for two", y=TARGET, alpha=0.3, s=15)
    plt.xscale("log")
    save_plot("05_cost_vs_rating.png", f"Average Cost versus Rating ({currency})",
              "Average cost for two (log scale)", "Aggregate rating")

    for number, column, name in [
        (6, "Has Online delivery", "online_delivery"),
        (7, "Has Table booking", "table_booking"),
    ]:
        stats = rated.groupby(column)[TARGET].agg(["mean", "count"])
        plt.figure(figsize=(7, 5))
        axis = sns.barplot(x=stats.index, y=stats["mean"], order=["No", "Yes"])
        axis.set_xticks([0, 1], [f"{v}\n(n={stats.loc[v, 'count']:,})" for v in ["No", "Yes"]])
        axis.bar_label(axis.containers[0], fmt="%.2f")
        save_plot(f"0{number}_{name}.png", f"Average Rating: {column} (rated only)",
                  column, "Average aggregate rating")

    columns = ["Average Cost for two", "Price range", "Votes", "Longitude",
               "Latitude", "Cuisine count", TARGET]
    plt.figure(figsize=(9, 7))
    sns.heatmap(rated[columns].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    save_plot("08_correlation_heatmap.png", "Numerical Correlation Heatmap (rated only)",
              "Feature", "Feature")
