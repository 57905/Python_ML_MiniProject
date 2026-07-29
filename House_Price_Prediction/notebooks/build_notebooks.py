"""
Builds the three project notebooks using nbformat, so they open cleanly
in Jupyter with real, runnable code cells + markdown explanations.
"""
import nbformat as nbf


def make_notebook(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    return nb


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


# ---------------------------------------------------------------------------
# 01_data_analysis.ipynb
# ---------------------------------------------------------------------------
cells_01 = [
    md("# 01 - Exploratory Data Analysis\n"
       "Initial look at `house_data.csv`: shape, types, missing values, "
       "distributions, and relationships with `price`."),
    code("import pandas as pd\n"
         "import numpy as np\n"
         "import matplotlib.pyplot as plt\n"
         "import seaborn as sns\n\n"
         "sns.set_style('whitegrid')\n"
         "df = pd.read_csv('../data/house_data.csv')\n"
         "df.head()"),
    md("## Shape & data types"),
    code("print('Shape:', df.shape)\n"
         "df.info()"),
    md("## Missing values"),
    code("df.isna().sum().sort_values(ascending=False)"),
    md("## Summary statistics"),
    code("df.describe(include='all').T"),
    md("## Price distribution"),
    code("fig, ax = plt.subplots(1, 2, figsize=(12, 4))\n"
         "sns.histplot(df['price'].dropna(), kde=True, ax=ax[0])\n"
         "ax[0].set_title('Price distribution')\n"
         "sns.boxplot(x=df['price'].dropna(), ax=ax[1])\n"
         "ax[1].set_title('Price boxplot (outliers)')\n"
         "plt.tight_layout()\n"
         "plt.show()"),
    md("## Area vs Price"),
    code("plt.figure(figsize=(6, 4))\n"
         "sns.scatterplot(data=df, x='area', y='price', hue='furnishingstatus', alpha=0.6)\n"
         "plt.title('Area vs Price')\n"
         "plt.show()"),
    md("## Correlation between numeric features"),
    code("numeric_df = df.select_dtypes(include=[np.number])\n"
         "plt.figure(figsize=(7, 5))\n"
         "sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm')\n"
         "plt.title('Correlation heatmap')\n"
         "plt.show()"),
    md("## Categorical feature impact on price"),
    code("cat_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating',\n"
         "            'airconditioning', 'prefarea', 'furnishingstatus']\n"
         "fig, axes = plt.subplots(3, 3, figsize=(14, 10))\n"
         "axes = axes.flatten()\n"
         "for i, col in enumerate(cat_cols):\n"
         "    sns.boxplot(data=df, x=col, y='price', ax=axes[i])\n"
         "    axes[i].set_title(col)\n"
         "for j in range(len(cat_cols), len(axes)):\n"
         "    fig.delaxes(axes[j])\n"
         "plt.tight_layout()\n"
         "plt.show()"),
    md("## Key takeaways\n"
       "- `area` has a clear positive relationship with `price`.\n"
       "- `airconditioning`, `prefarea`, and `furnishingstatus` visibly shift the price distribution.\n"
       "- A handful of missing values exist in `area`, `bathrooms`, and `furnishingstatus` "
       "— these are addressed in `02_data_cleaning.ipynb`."),
]

# ---------------------------------------------------------------------------
# 02_data_cleaning.ipynb
# ---------------------------------------------------------------------------
cells_02 = [
    md("# 02 - Data Cleaning & Feature Encoding\n"
       "Cleans missing values and encodes categorical columns using the "
       "shared logic in `src/preprocessing.py`, then saves a cleaned copy "
       "for reference."),
    code("import sys, os\n"
         "sys.path.append(os.path.abspath('../src'))\n"
         "import pandas as pd\n"
         "from preprocessing import load_data, clean_data, encode_features, get_feature_columns\n\n"
         "df = load_data('../data/house_data.csv')\n"
         "df.shape"),
    md("## Missing values before cleaning"),
    code("df.isna().sum()"),
    md("## Clean (impute missing values, drop duplicates)"),
    code("df_clean = clean_data(df)\n"
         "print('Missing after cleaning:')\n"
         "print(df_clean.isna().sum().sum())\n"
         "df_clean.head()"),
    md("## Encode categorical / binary columns"),
    code("df_encoded = encode_features(df_clean)\n"
         "df_encoded.head()"),
    md("## Verify feature columns match what the model expects"),
    code("get_feature_columns()"),
    md("## Save a cleaned+encoded copy (optional, for inspection)"),
    code("df_encoded.to_csv('../data/house_data_cleaned.csv', index=False)\n"
         "print('Saved cleaned dataset.')"),
]

# ---------------------------------------------------------------------------
# 03_model_training.ipynb
# ---------------------------------------------------------------------------
cells_03 = [
    md("# 03 - Model Training\n"
       "Trains a `RandomForestRegressor` on the cleaned/encoded data and "
       "evaluates it. This mirrors `src/train_model.py`, which is what the "
       "Streamlit app actually calls to produce `models/house_price_model.pkl`."),
    code("import sys, os\n"
         "sys.path.append(os.path.abspath('../src'))\n"
         "import pandas as pd\n"
         "import joblib\n"
         "from sklearn.ensemble import RandomForestRegressor\n"
         "from sklearn.model_selection import train_test_split\n"
         "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n\n"
         "from preprocessing import load_data, preprocess, get_feature_columns\n\n"
         "df = load_data('../data/house_data.csv')\n"
         "df = preprocess(df)\n"
         "feature_cols = get_feature_columns()\n"
         "X, y = df[feature_cols], df['price']\n"
         "X.shape, y.shape"),
    md("## Train / test split"),
    code("X_train, X_test, y_train, y_test = train_test_split(\n"
         "    X, y, test_size=0.2, random_state=42\n"
         ")\n"
         "len(X_train), len(X_test)"),
    md("## Train the model"),
    code("model = RandomForestRegressor(\n"
         "    n_estimators=300, max_depth=12, min_samples_leaf=3,\n"
         "    random_state=42, n_jobs=-1\n"
         ")\n"
         "model.fit(X_train, y_train)"),
    md("## Evaluate"),
    code("preds = model.predict(X_test)\n"
         "mae = mean_absolute_error(y_test, preds)\n"
         "rmse = mean_squared_error(y_test, preds) ** 0.5\n"
         "r2 = r2_score(y_test, preds)\n"
         "print(f'MAE:  {mae:,.0f}')\n"
         "print(f'RMSE: {rmse:,.0f}')\n"
         "print(f'R2:   {r2:.4f}')"),
    md("## Feature importance"),
    code("import matplotlib.pyplot as plt\n"
         "importances = pd.Series(model.feature_importances_, index=feature_cols)\n"
         "importances.sort_values().plot(kind='barh', figsize=(6, 5))\n"
         "plt.title('Feature Importance')\n"
         "plt.show()"),
    md("## Save the trained model artifact\n"
       "This writes the same `models/house_price_model.pkl` file that "
       "`src/predict.py` and the Streamlit app load at runtime."),
    code("artifact = {\n"
         "    'model': model,\n"
         "    'feature_columns': feature_cols,\n"
         "    'metrics': {'mae': mae, 'rmse': rmse, 'r2': r2},\n"
         "}\n"
         "os.makedirs('../models', exist_ok=True)\n"
         "joblib.dump(artifact, '../models/house_price_model.pkl')\n"
         "print('Saved model to ../models/house_price_model.pkl')"),
]

nbf.write(make_notebook(cells_01), "01_data_analysis.ipynb")
nbf.write(make_notebook(cells_02), "02_data_cleaning.ipynb")
nbf.write(make_notebook(cells_03), "03_model_training.ipynb")
print("Notebooks written.")
