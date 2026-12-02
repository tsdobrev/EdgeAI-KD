import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols


def avg_energy_and_latency_per_student(csv_path: str) -> None:
    """
    Load a processed edge CSV, filter out repetition_num == 0 rows,
    report basic counts, and print per-student timing/energy stats
    in a fixed student order.

    Fixed student order:
        mobilenet_v3_small
        mobilenet_v3_large
        efficientnet_b0
        efficientnet_b3
        resnet18
    """
    df = pd.read_csv(csv_path)

    # 1. filter out repetition_num == 0
    df_filtered = df[df["repetition_num"] != 0].copy()

    # 2. print number of remaining rows
    print(f"Number of rows after skipping repetition_num=0: {len(df_filtered)}")

    # 3. group by student and compute mean/std
    grouped = (
        df_filtered
        .groupby("student")
        .agg(
            energy_per_image_avg=("energy_per_image", "mean"),
            energy_per_image_std=("energy_per_image", "std"),
            ms_per_image_avg=("ms_per_image", "mean"),
            ms_per_image_std=("ms_per_image", "std"),
        )
        .reset_index()
    )

    # 4. enforce desired student order
    student_order = [
        "mobilenet_v3_small",
        "mobilenet_v3_large",
        "efficientnet_b0",
        "efficientnet_b3",
        "resnet18",
    ]
    grouped["student"] = pd.Categorical(
        grouped["student"],
        categories=student_order,
        ordered=True,
    )
    grouped = grouped.sort_values("student")

    # 5. print the aggregated stats
    print("\nPer-student energy and latency stats:")
    print(grouped.to_string(index=False))


def anova_latency_energy(csv_path: str, observed_metric: str) -> None:
    """
    Load the edge CSV, and for each student model perform an ANOVA
    on the observed metric (e.g., latency or energy) with teacher, temp, and alpha as factors.

    For each student s, the model is:
        {observed_metric} ~ C(teacher) + C(temp) + C(alpha)

    This tests:
    - Main effect of teacher (within student s)
    - Main effect of temp (within student s)
    - Main effect of alpha (within student s)
    No interaction terms are included.

    Rows with repetition_num == 0 are excluded.
    """
    # 1. Load File 1
    df = pd.read_csv(csv_path)
    
    # filter out repetition_num == 0
    df = df[df["repetition_num"] != 0].copy()

    student_order = [
        "mobilenet_v3_small",
        "mobilenet_v3_large",
        "efficientnet_b0",
        "efficientnet_b3",
        "resnet18",
    ]

    results = {}

    for s in student_order:
        df_s = df[df['student'] == s]

        # one-way ANOVA: teacher effect within this student
        model = ols(f'{observed_metric} ~ C(teacher) + C(temp) + C(alpha)', data=df_s).fit()
        anova_tbl = sm.stats.anova_lm(model, typ=2)

        results[s] = anova_tbl
        print(f"\n=== Student: {s} ===")
        print(anova_tbl)


def boxplots_latency_or_energy_per_student(
    csv_path: str,
    observed_metric: str,
    influence_factor: str = "teacher",
) -> None:
    """
    Create 5 boxplots (one per student) stacked vertically,
    each with multiple boxes for the chosen influence factor
    (teacher / temp / alpha) and observed metric.

    Parameters
    ----------
    csv_path : str
        Path to the processed edge CSV (e.g., edge_cifar10_distilled.csv).
    observed_metric : str
        Either "ms_per_image" (latency) or "energy_per_image" (energy).
    influence_factor : str
        One of {"teacher", "temp", "alpha"}; controls what is on the x-axis.
    """
    if observed_metric not in {"ms_per_image", "energy_per_image"}:
        raise ValueError("observed_metric must be 'ms_per_image' or 'energy_per_image'")

    if influence_factor not in {"teacher", "temp", "alpha"}:
        raise ValueError("influence_factor must be 'teacher', 'temp', or 'alpha'")

    df = pd.read_csv(csv_path)

    # Filter out repetition_num == 0
    df = df[df["repetition_num"] != 0].copy()

    student_order = [
        "mobilenet_v3_small",
        "mobilenet_v3_large",
        "efficientnet_b0",
        "efficientnet_b3",
        "resnet18",
    ]

    # Keep only expected students
    df = df[df["student"].isin(student_order)]

    # choose x-axis column and labels based on influence_factor
    x_col = influence_factor
    if influence_factor == "teacher":
        x_label = "Teacher"
        factor_title = "Teacher"
    elif influence_factor == "temp":
        x_label = "Temperature"
        factor_title = "Temperature"
    else:  # "alpha"
        x_label = r"$\alpha$"
        factor_title = r"Alpha $\alpha$"

    sns.set_theme(style="whitegrid")

    n_students = len(student_order)
    fig, axes = plt.subplots(
        nrows=n_students,
        ncols=1,
        figsize=(6, 3 * n_students),
        sharey=False,
    )

    if n_students == 1:
        axes = [axes]

    # y-axis label and big title depending on metric
    if observed_metric == "ms_per_image":
        y_label = "Latency (ms/image)"
        metric_title = "Latency"
    else:
        y_label = "Energy (J/image)"
        metric_title = "Energy"

    dataset = "CIFAR-100" if "cifar100" in csv_path else "CIFAR-10"
    big_title = f"{dataset}: {metric_title} per Student and {factor_title}"

    for ax, student in zip(axes, student_order):
        df_s = df[df["student"] == student]
        if df_s.empty or x_col not in df_s.columns:
            ax.set_visible(False)
            continue

        sns.boxplot(
            data=df_s,
            x=x_col,
            y=observed_metric,
            ax=ax,
        )

        ax.set_title(student)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

    fig.suptitle(big_title, fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.9999])
    plt.show()


