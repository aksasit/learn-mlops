from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import pandas as pd
import mlflow
import dagshub

dagshub.init(repo_owner='aksasit', repo_name='learn-mlops', mlflow=True)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a Random Forest Classifier model
rf = RandomForestClassifier(random_state=42)

# Define the hyperparameter grid for tuning
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20]
}

# Create a GridSearchCV object for hyperparameter tuning
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)

mlflow.set_experiment('MLOps-Breast-Cancer-Hyperparameter-Tuning')

with mlflow.start_run(run_name="GridSearch Parent") as parent:
    grid_search.fit(X_train, y_train)

    mlflow.set_tags({
        "Author": "Asit",
        "Project": "Breast Cancer Classification",
        "Experiment": "Hyperparameter Tuning",
        "Run Type": "GridSearch Parent"
    })

    # Log all the child runs from the grid search
    for i, params in enumerate(grid_search.cv_results_["params"]):
        with mlflow.start_run(
            run_name=f"GridSearch Combination {i + 1}",
            nested=True
        ) as child:
            mlflow.set_tags({
                "Run Type": "GridSearch Combination",
                "Combination Rank": str(i + 1)
            })
            mlflow.log_params(params)
            mlflow.log_metric("mean_test_score", grid_search.cv_results_["mean_test_score"][i])
            mlflow.log_metric("std_test_score", grid_search.cv_results_["std_test_score"][i])

    # Display the best hyperparameters and the corresponding score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_


    # Log params and metrics for the best model
    mlflow.log_params(best_params)
    mlflow.log_metric("best_score", best_score)

    # Log the train data
    train_df = X_train.copy()
    train_df['target'] = y_train
    train_df = mlflow.data.from_pandas(train_df)
    mlflow.log_input(train_df, "train")

    # Log the test data
    test_df = X_test.copy()
    test_df['target'] = y_test
    test_df = mlflow.data.from_pandas(test_df)
    mlflow.log_input(test_df, "test")

    # Log the source code
    mlflow.log_artifact(__file__)  # Log the current script as an artifact

    # Log the best model
    mlflow.sklearn.log_model(
        grid_search.best_estimator_,
        "best_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    print("Best Hyperparameters:", best_params)
    print("Best Cross-Validation Score:", best_score)