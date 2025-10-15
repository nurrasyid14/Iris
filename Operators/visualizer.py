# Operators/visualizer.py

import plotly.express as px
import plotly.graph_objects as go

def visualizer(data, labels, title="Cluster Visualization"):
    """
    Visualizes clustering results using Plotly.
    
    Parameters:
        data (list[list[float]]): Data points (2D or 3D).
        labels (list[int]): Cluster labels for each point.
        title (str): Optional plot title.
    """
    # Convert data + labels into a Plotly-friendly format
    dims = len(data[0])
    if dims not in (2, 3):
        raise ValueError("Only 2D or 3D data can be visualized.")

    # Build a dataframe-like structure
    points = []
    for p, l in zip(data, labels):
        point = {"cluster": str(l)}
        for i, val in enumerate(p):
            point[f"x{i+1}"] = val
        points.append(point)

    # --- 2D visualization ---
    if dims == 2:
        fig = px.scatter(
            points,
            x="x1",
            y="x2",
            color="cluster",
            title=title,
            symbol="cluster",
            opacity=0.8
        )

    # --- 3D visualization ---
    elif dims == 3:
        fig = px.scatter_3d(
            points,
            x="x1",
            y="x2",
            z="x3",
            color="cluster",
            title=title,
            symbol="cluster",
            opacity=0.8
        )

    fig.update_layout(
        template="plotly_white",
        legend_title_text="Clusters",
        title_x=0.5,
        scene=dict(
            xaxis_title="X1",
            yaxis_title="X2",
            zaxis_title="X3" if dims == 3 else None
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig.show()
