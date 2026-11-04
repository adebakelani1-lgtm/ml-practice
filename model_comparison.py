from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

wine = load_wine(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.2, random_state=42, stratify=wine.target
)
models = {
    "Decision tree": DecisionTreeClassifier(
        criterion="entropy", max_depth=3, random_state=42
    ),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "SVM": make_pipeline(StandardScaler(), SVC()),
}

# Compare using training folds, then check the held-out set.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    results = cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy")
    scores[name] = results.mean()
    print(f"{name}: CV accuracy {results.mean():.3f}, std {results.std():.3f}")

best_name = max(scores, key=scores.get)
best_model = models[best_name]
best_model.fit(X_train, y_train)
print("\nSelected model:", best_name)
print("Test accuracy:", round(accuracy_score(y_test, best_model.predict(X_test)), 3))
