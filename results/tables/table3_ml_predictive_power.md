| Model | Horizon (days) | Hyperparameters | Log loss | AUC |
|---|---|---|---|---|
| gaussian_process | 5 | {"kernel": "1.0 * RBF(1.0)"} | 0.6931 | 0.5000 |
| gaussian_process | 10 | {"kernel": "1.0 * RBF(1.0)"} | 0.6931 | 0.5000 |
| gaussian_process | 20 | {"kernel": "1.0 * RBF(1.0)"} | 0.6931 | 0.5000 |
| logistic | 5 | {"C": 0.01} | 0.6923 | 0.5221 |
| logistic | 10 | {"C": 0.01} | 0.6916 | 0.5267 |
| logistic | 20 | {"C": 0.01} | 0.6906 | 0.5314 |
| neural_net | 5 | {"hidden_layers": [16], "alpha": 0.01, "max_iter": 200} | 0.6933 | 0.5208 |
| neural_net | 10 | {"hidden_layers": [16], "alpha": 0.01, "max_iter": 200} | 0.6935 | 0.5258 |
| neural_net | 20 | {"hidden_layers": [16], "alpha": 0.01, "max_iter": 200} | 0.6946 | 0.5280 |
| tree | 5 | {"max_depth": 3, "min_samples_leaf": 100} | 0.6918 | 0.5169 |
| tree | 10 | {"max_depth": 3, "min_samples_leaf": 100} | 0.6922 | 0.5178 |
| tree | 20 | {"max_depth": 3, "min_samples_leaf": 100} | 0.6899 | 0.5246 |
| xgboost | 5 | {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 200} | 0.6909 | 0.5256 |
| xgboost | 10 | {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 200} | 0.6899 | 0.5326 |
| xgboost | 20 | {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 200} | 0.6885 | 0.5384 |
