import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parent / "wiki_figures"
folder.mkdir(exist_ok=True)

regular = pd.read_csv("data/MRegularSeasonCompactResults.txt")
tournament = pd.read_csv("data/MNCAATourneyCompactResults.txt")
seeds = pd.read_csv("data/MNCAATourneySeeds.txt")

# Display first five rows
print(regular.head())
print(tournament.head())
print(seeds.head())

# Display dataset sizes
print("Regular season:", regular.shape)
print("Tournament:", tournament.shape)
print("Seeds:", seeds.shape)

# Display column names
print("\nColumn Names:")
print(regular.columns.tolist())
print(tournament.columns.tolist())
print(seeds.columns.tolist())

# Check for missing values
print("\nMissing Values:")
print(regular.isnull().sum())
print(tournament.isnull().sum())
print(seeds.isnull().sum())

# Check for duplicate rows
print("\nDuplicate Rows:")
print(regular.duplicated().sum())
print(tournament.duplicated().sum())
print(seeds.duplicated().sum())

# Check the years covered
print("\nSeason Range:")
print("Regular:", regular["Season"].min(), regular["Season"].max())
print("Tournament:", tournament["Season"].min(), tournament["Season"].max())
print("Seeds:", seeds["Season"].min(), seeds["Season"].max())

seeds["SeedNum"] = seeds["Seed"].str[1:3].astype(int)

print("\nCleaned Tournament Seeds:")
print(seeds.head())

# Step 5: Clean tournament seed data
seeds["SeedNum"] = seeds["Seed"].str[1:3].astype(int)

print("\nCleaned Tournament Seeds:")
print(seeds.head())


wins = regular[["Season", "WTeamID", "WScore", "LScore"]].copy()

wins.columns = ["Season", "TeamID", "PointsScored", "PointsAllowed"]

wins["Win"] = 1

losses = regular[["Season", "LTeamID", "LScore", "WScore"]].copy()

losses.columns = ["Season", "TeamID", "PointsScored", "PointsAllowed"]

losses["Win"] = 0

games = pd.concat([wins, losses], ignore_index=True)

print("\nRestructured Regular Season Data:")
print(games.head())
print("Dataset size:", games.shape)


team_stats = games.groupby(["Season", "TeamID"]).agg(
    GamesPlayed=("Win", "count"),
    TotalWins=("Win", "sum"),
    WinPercentage=("Win", "mean"),
    AvgPointsScored=("PointsScored", "mean"),
    AvgPointsAllowed=("PointsAllowed", "mean")
).reset_index()

print("\nRegular Season Team Statistics:")
print(team_stats.head())
print("Dataset size:", team_stats.shape)



team_data = pd.merge( 
    team_stats,
    seeds[["Season", "TeamID", "SeedNum"]],
    on=["Season", "TeamID"],
    how="inner"
)

print("\nCombined Team Data:")
print(team_data.head().to_string(index=False))
print("Dataset size:", team_data.shape)


matchups = tournament.merge(
    team_data,
    left_on=["Season", "WTeamID"],
    right_on=["Season", "TeamID"],
    how="inner"
)

matchups = matchups.merge(
    team_data,
    left_on=["Season", "LTeamID"],
    right_on=["Season", "TeamID"],
    how="inner",
    suffixes=("_W", "_L")
)

print("\nCombined Matchup Data:")
print(matchups.head())
print("Dataset size:", matchups.shape)
print("Columns:", matchups.columns.tolist())


a_won = matchups["WTeamID"] < matchups["LTeamID"]

# Create a new dataset
model_data = pd.DataFrame()

model_data["Season"] = matchups["Season"]
model_data["Win"] = a_won.astype(int)

model_data["SeedDiff"] = np.where(
    a_won,
    matchups["SeedNum_W"] - matchups["SeedNum_L"],
    matchups["SeedNum_L"] - matchups["SeedNum_W"]
)

model_data["WinPctDiff"] = np.where(
    a_won,
    matchups["WinPercentage_W"] - matchups["WinPercentage_L"],
    matchups["WinPercentage_L"] - matchups["WinPercentage_W"]
)

model_data["PointsScoredDiff"] = np.where(
    a_won,
    matchups["AvgPointsScored_W"] - matchups["AvgPointsScored_L"],
    matchups["AvgPointsScored_L"] - matchups["AvgPointsScored_W"]
)

model_data["PointsAllowedDiff"] = np.where(
    a_won,
    matchups["AvgPointsAllowed_W"] - matchups["AvgPointsAllowed_L"],
    matchups["AvgPointsAllowed_L"] - matchups["AvgPointsAllowed_W"]
)

print("\nFinal Modeling Dataset:")
print(model_data.head().to_string(index=False))
print("Dataset size:", model_data.shape)

print("\nResponse Variable Distribution:")
print(model_data["Win"].value_counts())

print("\nMissing Values:")
print(model_data.isnull().sum())

# Split into training/test sets

train = model_data[model_data["Season"] <= 2015]

validation = model_data[
    (model_data["Season"] >= 2016) &
    (model_data["Season"] <= 2019)
]

test = model_data[model_data["Season"] >= 2021]

# Define predictor variables
features = [
    "SeedDiff",
    "WinPctDiff",
    "PointsScoredDiff",
    "PointsAllowedDiff"
]


X_train = train[features]
y_train = train["Win"]

X_val = validation[features]
y_val = validation["Win"]

X_test = test[features]
y_test = test["Win"]


print("\nData Split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# Model 1: Logistic Regression

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train_scaled, y_train)
log_predictions = log_model.predict(X_val_scaled)

log_accuracy = accuracy_score(y_val, log_predictions)

print("\nLogistic Regression Results:")
print("Validation Accuracy:", log_accuracy)
print("Coefficients:", log_model.coef_)
print("Intercept:", log_model.intercept_)

# Model 2: K-Nearest Neighbors

from sklearn.neighbors import KNeighborsClassifier

best_k = None
best_accuracy = -1

print("\nKNN Validation Results:")

for k in [3, 5, 7, 9, 11, 15, 21, 31]:

    knn_model = KNeighborsClassifier(n_neighbors=k)

    knn_model.fit(X_train_scaled, y_train)

    knn_predictions = knn_model.predict(X_val_scaled)

    knn_accuracy = accuracy_score(y_val, knn_predictions)

    print("K =", k, "Accuracy:", knn_accuracy)

    if knn_accuracy > best_accuracy:
        best_accuracy = knn_accuracy
        best_k = k

print("\nBest K:", best_k)
print("Best Validation Accuracy:", best_accuracy)


from sklearn.metrics import brier_score_loss

# Logistic Regression test predictions
log_test = log_model.predict(X_test_scaled)
log_prob = log_model.predict_proba(X_test_scaled)[:, 1]


knn_final = KNeighborsClassifier(n_neighbors=best_k)
knn_final.fit(X_train_scaled, y_train)

# KNN test predictions
knn_test = knn_final.predict(X_test_scaled)
knn_prob = knn_final.predict_proba(X_test_scaled)[:, 1]

baseline = (X_test["SeedDiff"] < 0).astype(int)

log_test_acc = accuracy_score(y_test, log_test)
knn_test_acc = accuracy_score(y_test, knn_test)
baseline_acc = accuracy_score(y_test, baseline)


print("\nFinal Test Results:")

print("Logistic Regression Accuracy:", log_test_acc)
print("KNN Accuracy:", knn_test_acc)
print("Baseline Accuracy:", baseline_acc)


log_prob = log_model.predict_proba(X_test_scaled)[:, 1]
knn_prob = knn_final.predict_proba(X_test_scaled)[:, 1]

log_brier = brier_score_loss(y_test, log_prob)
knn_brier = brier_score_loss(y_test, knn_prob)

print("Logistic Regression Brier Score:", log_brier)
print("KNN Brier Score:", knn_brier)


models = [
    "Logistic Regression",
    "KNN",
    "Seed Baseline"
]

accuracies = [
    log_test_acc * 100,
    knn_test_acc * 100,
    baseline_acc * 100
]


#model comparison visual
plt.figure(figsize=(8, 5))

bars = plt.bar(
    models,
    accuracies,
    color=["steelblue", "orange", "gray"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.ylabel("Test Accuracy (%)")
plt.title("Comparison of Model Prediction Accuracy")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("model_accuracy.png", dpi=300)
plt.show()


#Logistic Regression Coefficient Graph

coefficients = log_model.coef_[0]

plt.figure(figsize=(9, 5))

bars = plt.barh(
    features,
    coefficients,
    color=["steelblue" if c > 0 else "orange"
           for c in coefficients]
)

plt.axvline(0, color="black", linewidth=1)

plt.bar_label(bars, fmt="%.4f", padding=3)

plt.xlabel("Coefficient Value (Standardized Features)")
plt.title("Logistic Regression Feature Coefficients")
plt.tight_layout()

plt.savefig("logistic_coefficients.png", dpi=300)
plt.show()



#KNN Validation Accuracy Graph

k_values = [3, 5, 7, 9, 11, 15, 21, 31]
validation_accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, predictions)

    validation_accuracies.append(accuracy * 100)

plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    validation_accuracies,
    marker="o",
    color="steelblue"
)

plt.scatter(
    best_k,
    best_accuracy * 100,
    color="orange",
    s=120,
    label=f"Selected K = {best_k}"
)

plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Validation Accuracy (%)")
plt.title("KNN Validation Accuracy for Different K Values")
plt.xticks(k_values)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(folder / "knn_validation.png", dpi=300)
plt.show()


#Brier Score Comparison

model_names = ["Logistic Regression", "KNN"]

brier_scores = [log_brier, knn_brier]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    model_names,
    brier_scores,
    color=["steelblue", "orange"]
)

plt.bar_label(bars, fmt="%.4f")

plt.ylabel("Brier Score (Lower is Better)")
plt.title("Comparison of Model Brier Scores")
plt.ylim(0, 0.30)
plt.tight_layout()

plt.savefig(folder / "brier_scores.png", dpi=300)
plt.show()


# Training, Validation, and Testing Split Graph

import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parent / "wiki_figures"
folder.mkdir(exist_ok=True)

groups = ["Training", "Validation", "Testing"]
counts = [len(train), len(validation), len(test)]

plt.figure(figsize=(8, 5))

bars = plt.bar(groups, counts, color=["steelblue", "orange", "gray"])
plt.bar_label(bars)

plt.title("Training, Validation, and Testing Split")
plt.ylabel("Number of Games")
plt.ylim(0, max(counts) * 1.2)

plt.tight_layout()
plt.savefig(folder / "data_split.png", dpi=300)
plt.show()

