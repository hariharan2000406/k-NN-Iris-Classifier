

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
X, y = iris.data, iris.target
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
accuracy = knn.score(X_test, y_test)
print(f"k=3 test accuracy: {accuracy * 100:.2f}%")

k_values = list(range(1, 21))
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    accuracies.append(model.score(X_test, y_test))

best_idx = int(np.argmax(accuracies))
best_k = k_values[best_idx]
best_acc = accuracies[best_idx]
print(f"\nBest k: {best_k}  (test accuracy: {best_acc * 100:.2f}%)")

results_table = pd.DataFrame({"k": k_values, "accuracy": accuracies})
print("\nAccuracy by k:")
print(results_table.to_string(index=False))

final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train, y_train)
y_pred_final = final_knn.predict(X_test)
final_acc = accuracy_score(y_test, y_pred_final)

print(f"\nFinal model (k={best_k}) test accuracy: {final_acc * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred_final)
print("Confusion matrix:")
print(cm)


joblib.dump(
    {"model": final_knn, "k": best_k, "feature_names": list(iris.feature_names),
     "target_names": list(target_names)},
    "model/knn_classifier.pkl",
)
print("\nModel saved to model/knn_classifier.pkl")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(k_values, [a * 100 for a in accuracies], marker="o", color="#4C72B0")
ax.axvline(best_k, color="red", linestyle="--", alpha=0.6, label=f"Best k = {best_k}")
ax.set_xlabel("k (number of neighbours)")
ax.set_ylabel("Test accuracy (%)")
ax.set_title("k-NN Accuracy vs k")
ax.set_xticks(k_values)
ax.legend()
fig.tight_layout()
fig.savefig("model/knn_accuracy_vs_k.png", dpi=150)
print("Plot saved to model/knn_accuracy_vs_k.png")

fig2, ax2 = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names).plot(
    ax=ax2, cmap="Greens", colorbar=False
)
ax2.set_title(f"k-NN Confusion Matrix (k={best_k})")
fig2.tight_layout()
fig2.savefig("model/knn_confusion_matrix.png", dpi=150)
print("Confusion matrix plot saved to model/knn_confusion_matrix.png")
