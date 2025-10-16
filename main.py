# main.py

from Operators.clustering import KMeans, Hierarchical, ThreeNN, FiveNN
from Operators.visualizer import visualizer
from Operators.evaluator import accuracy, precision, recall
from dataset import iris

# --- Optional extra metric for clustering ---
from collections import Counter
def purity_score(y_true, y_pred):
    clusters = {}
    for true, pred in zip(y_true, y_pred):
        clusters.setdefault(pred, []).append(true)
    total = len(y_true)
    pure = sum(Counter(vals).most_common(1)[0][1] for vals in clusters.values())
    return pure / total if total > 0 else 0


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
        visualizer(data, preds, title=f"{name} Classification", save_html=True)

        acc = accuracy(true_labels, preds)
        prec = precision(true_labels, preds)
        rec = recall(true_labels, preds)

        print(f"Accuracy:  {acc:.3f}")
        print(f"Precision: {prec:.3f}")
        print(f"Recall:    {rec:.3f}")

    else:
        model.fit(data)
        preds = model.labels_
        visualizer(data, preds, title=f"{name} Clustering", save_html=True)

        purity = purity_score(true_labels, preds)
        print(f"Purity: {purity:.3f}")

    print("-------------------------------")

print("\nAll methods completed successfully ✅")
