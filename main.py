# main.py

from Operators.clustering import KMeans, Hierarchical, ThreeNN, FiveNN
from Operators.visualizer import visualizer
from Operators.evaluator import accuracy, precision, recall
from dataset import iris

# --- 1. Load dataset ---
data = iris.data.tolist()
true_labels = iris.target.tolist()

print("=== Running All Clustering and Classification Methods ===\n")

# --- 2. Define models to run ---
models = [
    KMeans(k=3),
    Hierarchical(n_clusters=3),
    ThreeNN(),
    FiveNN()
]

# --- 3. Loop through and run each method ---
for model in models:
    name = model.__class__.__name__
    print(f"\n--- {name} ---")

    # Fit and predict
    if isinstance(model, (ThreeNN, FiveNN)):
        model.fit(data, true_labels)
        preds = model.predict(data)
    else:
        model.fit(data)
        preds = model.labels_

    # Visualization
    visualizer(data, preds, title=f"{name} Clustering")

    # Evaluation
    acc = accuracy(true_labels, preds)
    prec = precision(true_labels, preds)
    rec = recall(true_labels, preds)

    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print("-------------------------------")

print("\nAll methods completed successfully ✅")
