import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn import tree
import plotly.figure_factory as ff
import plotly.graph_objects as go
import numpy as np

# -------------------------------
# LOGISTIC REGRESSION
# -------------------------------
def train_logistic(df, return_metrics=False, return_preds=False):
    df_processed = preprocess(df)
    X = df_processed.drop("y", axis=1)
    y = df_processed["y"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose().round(2)
    conf_matrix = pd.DataFrame(confusion_matrix(y_test, y_pred),
                               index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
    
    results = (report_df, conf_matrix)

    if return_metrics:
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 2),
            "precision": round(precision_score(y_test, y_pred), 2),
            "recall": round(recall_score(y_test, y_pred), 2),
            "f1_score": round(f1_score(y_test, y_pred), 2)
        }
        results += (metrics,)
    
    if return_preds:
        preds_df = X_test.copy()
        preds_df["y_true"] = y_test
        preds_df["y_pred"] = y_pred
        results += (preds_df,)
    
    return results

# -------------------------------
# DECISION TREE
# -------------------------------
def train_tree(df, max_depth=5, min_samples_split=2, return_metrics=False, return_preds=False):
    df_processed = preprocess(df)
    X = df_processed.drop("y", axis=1)
    y = df_processed["y"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose().round(2)
    conf_matrix = pd.DataFrame(confusion_matrix(y_test, y_pred),
                               index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])

    results = (report_df, conf_matrix)

    if return_metrics:
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 2),
            "precision": round(precision_score(y_test, y_pred), 2),
            "recall": round(recall_score(y_test, y_pred), 2),
            "f1_score": round(f1_score(y_test, y_pred), 2)
        }
        results += (metrics,)
    
    if return_preds:
        preds_df = X_test.copy()
        preds_df["y_true"] = y_test
        preds_df["y_pred"] = y_pred
        results += (preds_df,)
    
    return results

# -------------------------------
# LOGISTIC REGRESSION FEATURE IMPORTANCE
# -------------------------------
def logistic_feature_importance(df):
    """
    Returns a Plotly bar chart of logistic regression coefficients
    """
    df_processed = preprocess(df)
    X = df_processed.drop("y", axis=1)
    y = df_processed["y"]

    # Train Logistic Regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # Get coefficients
    coef = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.coef_[0]
    }).sort_values(by="coefficient", ascending=True)

    # Plotly bar chart
    colors = ['#B91C1C' if c < 0 else '#F97316' for c in coef['coefficient']]
    fig = go.Figure(
        go.Bar(
            x=coef['coefficient'],
            y=coef['feature'],
            orientation='h',
            marker_color=colors
        )
    )
    fig.update_layout(
        title="Logistic Regression Feature Importance",
        yaxis=dict(autorange="reversed"),
        template="plotly_white"
    )

    return fig

# -------------------------------
# INTERACTIVE DECISION TREE VISUALIZATION
# -------------------------------
def decision_tree_visual(df, max_depth=5, min_samples_split=2):
    """
    Returns:
    - fig_tree: matplotlib figure of the decision tree
    - fig_feat: plotly figure of feature importances
    """
    df_processed = preprocess(df)
    X = df_processed.drop("y", axis=1)
    y = df_processed["y"]

    # Train Decision Tree
    model = tree.DecisionTreeClassifier(
        max_depth=max_depth, 
        min_samples_split=min_samples_split,
        random_state=42
    )
    model.fit(X, y)

    # ---- Feature Importance (Plotly Bar Chart) ----
    feat_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values(by='importance', ascending=False)

    fig_feat = go.Figure(
        go.Bar(
            x=feat_importance['importance'],
            y=feat_importance['feature'],
            orientation='h',
            marker_color='#F97316'
        )
    )
    fig_feat.update_layout(
        title="Feature Importances",
        yaxis=dict(autorange="reversed"),
        template="plotly_white"
    )

    # ---- Decision Tree Plot (Matplotlib) ----
    fig_tree, ax = plt.subplots(figsize=(20, 10))
    tree.plot_tree(
        model, 
        feature_names=X.columns, 
        class_names=["No", "Yes"], 
        filled=True, 
        fontsize=10
    )
    plt.tight_layout()

    return fig_tree, fig_feat

# -------------------------------
# DATA VISUALIZATIONS
# -------------------------------
def generate_visuals(df):
    visuals = {}

    # Target distribution
    fig, ax = plt.subplots()
    sns.countplot(x="y", data=df, ax=ax)
    ax.set_title("Target Variable Distribution")
    visuals["Target Distribution"] = fig

    # Age distribution
    fig, ax = plt.subplots()
    sns.histplot(df["age"], bins=20, kde=True, color="skyblue", ax=ax)
    ax.set_title("Age Distribution")
    visuals["Age Distribution"] = fig

    # Job vs Target
    fig, ax = plt.subplots(figsize=(8,4))
    sns.countplot(x="job", hue="y", data=df, ax=ax)
    plt.xticks(rotation=45)
    ax.set_title("Job vs Term Deposit Subscription")
    visuals["Job vs Target"] = fig

    return visuals

# -------------------------------
# PREPROCESSING
# -------------------------------
def preprocess(df):
    df = df.copy()
    # Convert target to binary
    df["y"] = df["y"].map({"yes":1, "no":0})

    # Convert categorical variables to dummies
    categorical_cols = df.select_dtypes(include="object").columns
    categorical_cols = [col for col in categorical_cols if col != "y"]
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    return df


