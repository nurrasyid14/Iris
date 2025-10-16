# Operators/visualizer.py

import plotly.express as px

def visualizer(data, labels, title="Cluster Visualization", save_html=False):
    """
    Visualizes clustering results using Plotly.
    Supports 2D/3D; auto-reduces higher-dimensional data to 2D.
    If save_html=True, saves plot as an .html file instead of opening it.
    """
    dims = len(data[0])

    # Reduce >3D to 2D (first two features)
    if dims > 3:
        print(f"Data has {dims} dimensions — reducing to first 2 features for visualization.")
        data = [point[:2] for point in data]
        dims = 2

    # Prepare data for Plotly
    points = []
    for p, l in zip(data, labels):
        row = {"cluster": str(l)}
        for i, val in enumerate(p):
            row[f"x{i+1}"] = val
        points.append(row)

    # 2D or 3D scatter
    if dims == 2:
        fig = px.scatter(points, x="x1", y="x2", color="cluster",
                         title=title, symbol="cluster", opacity=0.8)
    else:
        fig = px.scatter_3d(points, x="x1", y="x2", z="x3", color="cluster",
                            title=title, symbol="cluster", opacity=0.8)

    fig.update_layout(
        template="plotly_white",
        legend_title_text="Clusters",
        title_x=0.5,
        margin=dict(l=0, r=0, b=0, t=40)
    )

    if save_html:
        filename = title.replace(" ", "_") + ".html"
        fig.write_html(filename)
        print(f"Saved visualization as: {filename}")
    else:
        fig.show()
