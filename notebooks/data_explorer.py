import marimo

__generated_with = "0.23.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from claimbench.use_cases.data_explorer import (
        discover_selectable_directories,
        load_data_explorer_bundle,
    )

    return discover_selectable_directories, load_data_explorer_bundle, mo, pd


@app.cell
def _(mo):
    mo.md(r"""
    # ClaimBench AI Analysis Workspace

    Select the data directories to load. The notebook intentionally exposes clean
    DataFrames and avoids prebuilt analysis cells, so you can ask marimo AI to
    create exactly the plots and tables you need.
    """)
    return


@app.cell
def _(mo):
    cli_args = mo.cli_args() if hasattr(mo, "cli_args") else {}
    root_arg = cli_args.get("root-dir") or cli_args.get("root_dir") or "data"
    allow_outside_arg = str(cli_args.get("allow-outside-data", "false")).lower() in {
        "1",
        "true",
        "yes",
    }
    return allow_outside_arg, root_arg


@app.cell
def _(mo, root_arg):
    root_dir = mo.ui.text(value=str(root_arg), label="Root directory")
    include_runs = mo.ui.checkbox(value=True, label="Include benchmark runs")
    include_processed = mo.ui.checkbox(value=True, label="Include processed datasets")
    include_raw = mo.ui.checkbox(value=True, label="Include raw PDFs/CSVs")
    return include_processed, include_raw, include_runs, root_dir


@app.cell
def _(include_processed, include_raw, include_runs, mo, root_dir):
    mo.vstack(
        [
            mo.md("## Load Data"),
            root_dir,
            mo.hstack([include_runs, include_processed, include_raw]),
        ]
    )
    return


@app.cell
def _(
    allow_outside_arg,
    discover_selectable_directories,
    include_processed,
    include_raw,
    include_runs,
    root_dir,
):
    try:
        directory_df = discover_selectable_directories(
            root_dir.value,
            include_runs=include_runs.value,
            include_processed=include_processed.value,
            include_raw=include_raw.value,
            allow_outside_data=allow_outside_arg,
        )
        directory_error = ""
    except Exception as exc:
        directory_df = None
        directory_error = str(exc)
    return directory_df, directory_error


@app.cell
def _(directory_df, mo):
    if directory_df is None or directory_df.empty:
        directory_options = []
        default_selection = []
    else:
        directory_options = directory_df["relative_path"].astype(str).tolist()
        default_selection = [
            path for path in ("runs", "processed", "raw") if path in set(directory_options)
        ]
        if not default_selection and directory_options:
            default_selection = [directory_options[0]]

    selected_dirs = mo.ui.multiselect(
        options=directory_options,
        value=default_selection,
        label="Directories to load",
    )
    return (selected_dirs,)


@app.cell
def _(directory_error, mo, selected_dirs):
    if directory_error:
        selector_display = mo.md(f"**Directory error:** `{directory_error}`")
    else:
        selector_display = selected_dirs
    selector_display
    return


@app.cell
def _(
    allow_outside_arg,
    include_processed,
    include_raw,
    include_runs,
    load_data_explorer_bundle,
    root_dir,
    selected_dirs,
):
    bundle = load_data_explorer_bundle(
        root_dir.value,
        selected_dirs=selected_dirs.value,
        include_runs=include_runs.value,
        include_processed=include_processed.value,
        include_raw=include_raw.value,
        allow_outside_data=allow_outside_arg,
    )
    files_df = bundle.files_df
    runs_df = bundle.runs_df
    global_df = bundle.global_df
    category_df = bundle.category_df
    sample_df = bundle.sample_df
    predictions_df = bundle.predictions_df
    datasets_df = bundle.datasets_df
    raw_files_df = bundle.raw_files_df
    joined_df = bundle.joined_df
    return bundle, category_df, files_df, joined_df, runs_df


@app.cell
def _(bundle, files_df, joined_df, mo, pd):
    selected = ", ".join(path.name for path in bundle.selected_dirs)
    loaded_tables_df = pd.DataFrame(
        [
            {"name": "files_df", "rows": len(files_df), "purpose": "File inventory for selected dirs"},
            {"name": "runs_df", "rows": len(bundle.runs_df), "purpose": "One row per benchmark run"},
            {
                "name": "global_df",
                "rows": len(bundle.global_df),
                "purpose": "Global benchmark metrics",
            },
            {
                "name": "category_df",
                "rows": len(bundle.category_df),
                "purpose": "Category-level quality metrics",
            },
            {
                "name": "sample_df",
                "rows": len(bundle.sample_df),
                "purpose": "Document-level metrics",
            },
            {
                "name": "predictions_df",
                "rows": len(bundle.predictions_df),
                "purpose": "Raw and parsed model predictions",
            },
            {
                "name": "datasets_df",
                "rows": len(bundle.datasets_df),
                "purpose": "Processed dataset rows and rendered image counts",
            },
            {
                "name": "raw_files_df",
                "rows": len(bundle.raw_files_df),
                "purpose": "Raw PDF/CSV inventory",
            },
            {
                "name": "joined_df",
                "rows": len(joined_df),
                "purpose": "sample_df joined with predictions_df",
            },
        ]
    )
    mo.vstack(
        [
            mo.md(
                f"""
                ## Data Ready

                Root: `{bundle.root_dir}`

                Selected directories: `{selected or "none"}`
                """
            ),
            loaded_tables_df,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Prompt marimo AI

    Use the chat/sidebar to generate new cells against the loaded variables:
    `files_df`, `runs_df`, `global_df`, `category_df`, `sample_df`,
    `predictions_df`, `datasets_df`, `raw_files_df`, and `joined_df`.
    """)
    return


@app.cell
def _():
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Value Similarity Score by Category and Model

    The grouped bar chart below compares the `value_similarity_score` across different document categories and models. The categories are sorted in descending order based on the highest value similarity score achieved by the best-performing model in each category.
    """)
    return


@app.cell
def _(category_df):
    import altair as alt

    # Calculate the maximum value_similarity_score for each category to determine the sort order
    category_max_sim = category_df.groupby('category')['value_similarity_score'].max()
    sorted_categories_sim = category_max_sim.sort_values(ascending=False).index.tolist()

    # Create the grouped bar chart using Altair
    similarity_chart = alt.Chart(category_df).mark_bar().encode(
        x=alt.X(
            'category:N', 
            sort=sorted_categories_sim, 
            title='Document Category',
            axis=alt.Axis(labelAngle=-45)
        ),
        y=alt.Y(
            'value_similarity_score:Q', 
            title='Value Similarity Score',
            scale=alt.Scale(domain=[0, 1])
        ),
        xOffset=alt.XOffset('model_name:N', sort='-y'),
        color=alt.Color('model_name:N', title='Model'),
        tooltip=[
            alt.Tooltip('category:N', title='Category'),
            alt.Tooltip('model_name:N', title='Model'),
            alt.Tooltip('value_similarity_score:Q', title='Value Similarity', format='.3f'),
            alt.Tooltip('doc_count:Q', title='Document Count')
        ]
    ).properties(
        width=800,
        height=450,
        title='Value Similarity Score Comparison by Category and Model'
    ).configure_axis(
        labelFontSize=12,
        titleFontSize=14
    ).configure_legend(
        titleFontSize=13,
        labelFontSize=12,
        orient='top-right'
    )

    similarity_chart
    return (alt,)


@app.cell
def _(alt, category_df):
    category_max_f1 = category_df.groupby('category')['key_f1'].max()
    sorted_categories_f1 = category_max_f1.sort_values(ascending=False).index.tolist()

    f1_chart = alt.Chart(category_df).mark_bar().encode(
        x=alt.X(
            'category:N', 
            sort=sorted_categories_f1, 
            title='Document Category',
            axis=alt.Axis(labelAngle=-45)
        ),
        y=alt.Y(
            'key_f1:Q', 
            title='Key F1 Score',
            scale=alt.Scale(domain=[0, 1])
        ),
        xOffset=alt.XOffset('model_name:N', sort='-y'),
        color=alt.Color('model_name:N', title='Model'),
        tooltip=[
            alt.Tooltip('category:N', title='Category'),
            alt.Tooltip('model_name:N', title='Model'),
            alt.Tooltip('key_f1:Q', title='Key F1 Score', format='.3f'),
            alt.Tooltip('doc_count:Q', title='Document Count')
        ]
    ).properties(
        width=800,
        height=450,
        title='Key F1 Score Comparison by Category and Model'
    ).configure_axis(
        labelFontSize=12,
        titleFontSize=14
    ).configure_legend(
        titleFontSize=13,
        labelFontSize=12,
        orient='top-right'
    )

    f1_chart
    return


@app.cell
def _(alt, category_df, pd, runs_df):
    _gds_df = category_df[category_df['category'].astype(str).str.upper() == 'GDS'].copy()

    _merged_gds_df = pd.merge(
        _gds_df,
        runs_df[['model_name', 'cost_per_doc', 'latency_mode', 'backend']].drop_duplicates(subset=['model_name']),
        on='model_name',
        how='left'
    )

    _gds_chart = alt.Chart(_merged_gds_df).mark_bar().encode(
        x=alt.X('value_similarity_score:Q', title='Value Similarity Score'),
        y=alt.Y('model_name:N', sort='-x', title='Model'),
        color=alt.Color('model_name:N', legend=None),
        tooltip=[
            alt.Tooltip('model_name:N', title='Model'),
            alt.Tooltip('value_similarity_score:Q', title='Value Similarity', format='.3f'),
            alt.Tooltip('key_f1:Q', title='Key F1 Score', format='.3f'),
            alt.Tooltip('cost_per_doc:Q', title='Cost per Doc ($)', format='.4f'),
            alt.Tooltip('backend:N', title='Backend'),
            alt.Tooltip('doc_count:Q', title='Document Count')
        ]
    ).properties(
        width=700,
        height=350,
        title='Best Performing Models on GDS Document Category (Sorted by Similarity)'
    ).configure_axis(
        labelFontSize=12,
        titleFontSize=14
    ).configure_title(
        fontSize=16
    )

    _gds_chart
    return


@app.cell
def _(joined_df, pd):
    _qianfan_df = joined_df[joined_df['model_name'].str.contains('Qianfan', case=False, na=False)].drop_duplicates(subset=['sample_id'])
    _glm_df = joined_df[joined_df['model_name'].str.contains('GLM', case=False, na=False)].drop_duplicates(subset=['sample_id'])

    _cols_to_keep = ['sample_id', 'pdfClaimId', 'category', 'model_name', 'key_f1', 'value_similarity_score']

    _merged_docs = pd.merge(
        _qianfan_df[_cols_to_keep],
        _glm_df[['sample_id', 'model_name', 'key_f1', 'value_similarity_score']],
        on='sample_id',
        suffixes=('_qianfan', '_glm')
    )

    _anomalous_docs = _merged_docs[
        (_merged_docs['key_f1_qianfan'] > _merged_docs['key_f1_glm']) &
        (_merged_docs['value_similarity_score_qianfan'] < _merged_docs['value_similarity_score_glm'])
    ]

    _anomalous_docs.sort_values(by=['category', 'sample_id']).reset_index(drop=True)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
