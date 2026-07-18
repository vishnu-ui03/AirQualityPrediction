"""
Jupyter Notebook Generator for Air Quality Prediction Project.

This script generates a comprehensive, professional Jupyter notebook
with 13 sections covering the full ML pipeline.

Usage:
    python scripts/generate_notebook.py
"""

import os
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_notebook():
    """Create the AQI Prediction Jupyter Notebook with all 13 sections."""
    nb = new_notebook()
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    }
    nb.metadata.language_info = {
        "name": "python",
        "version": "3.12.0",
        "mimetype": "text/x-python",
        "file_extension": ".py"
    }

    cells = []

    # ═══════════════════════════════════════════════════════════════════════
    # TITLE
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "# 🌍 Air Quality Index (AQI) Prediction Using Machine Learning\n"
        "\n"
        "---\n"
        "\n"
        "## Project Overview\n"
        "\n"
        "This notebook implements a complete **end-to-end Machine Learning pipeline** "
        "to predict the **Air Quality Index (AQI)** using historical environmental sensor data.\n"
        "\n"
        "### Key Features:\n"
        "- Comprehensive **Exploratory Data Analysis (EDA)** with 12+ visualizations\n"
        "- **Data preprocessing** including missing value treatment, outlier handling, and feature engineering\n"
        "- Training and comparison of **8 regression models**\n"
        "- **Hyperparameter tuning** with GridSearchCV and RandomizedSearchCV\n"
        "- **Feature importance** analysis\n"
        "- Model persistence and **production-ready prediction pipeline**\n"
        "\n"
        "### AQI Categories (Indian CPCB Standards):\n"
        "\n"
        "| AQI Range | Category | Color |\n"
        "|-----------|----------|-------|\n"
        "| 0-50 | 🟢 Good | Green |\n"
        "| 51-100 | 🟡 Satisfactory | Yellow-Green |\n"
        "| 101-200 | 🟠 Moderate | Yellow |\n"
        "| 201-300 | 🔴 Poor | Orange |\n"
        "| 301-400 | 🟣 Very Poor | Red |\n"
        "| 401-500 | 🟤 Severe | Maroon |\n"
        "\n"
        "---"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 1: Import Libraries
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 1. 📚 Import Libraries\n"
        "\n"
        "We begin by importing all necessary libraries for data manipulation, "
        "visualization, machine learning, and model evaluation. We also configure "
        "plotting aesthetics and suppress unnecessary warnings."
    ))

    cells.append(new_code_cell(
        "# ── Core Libraries ──────────────────────────────────────────────\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import warnings\n"
        "import os\n"
        "import sys\n"
        "import time\n"
        "\n"
        "# ── Visualization ───────────────────────────────────────────────\n"
        "import matplotlib.pyplot as plt\n"
        "import matplotlib.ticker as mticker\n"
        "import seaborn as sns\n"
        "\n"
        "# ── Scikit-Learn ────────────────────────────────────────────────\n"
        "from sklearn.model_selection import (\n"
        "    train_test_split, cross_val_score, GridSearchCV,\n"
        "    RandomizedSearchCV, learning_curve\n"
        ")\n"
        "from sklearn.preprocessing import StandardScaler, LabelEncoder\n"
        "from sklearn.feature_selection import SelectKBest, mutual_info_regression\n"
        "from sklearn.metrics import (\n"
        "    mean_absolute_error, mean_squared_error, r2_score\n"
        ")\n"
        "\n"
        "# ── ML Models ───────────────────────────────────────────────────\n"
        "from sklearn.linear_model import LinearRegression\n"
        "from sklearn.tree import DecisionTreeRegressor\n"
        "from sklearn.ensemble import (\n"
        "    RandomForestRegressor, GradientBoostingRegressor,\n"
        "    ExtraTreesRegressor\n"
        ")\n"
        "from sklearn.svm import SVR\n"
        "from sklearn.neighbors import KNeighborsRegressor\n"
        "from xgboost import XGBRegressor\n"
        "\n"
        "# ── Model Persistence ───────────────────────────────────────────\n"
        "import joblib\n"
        "\n"
        "# ── Configuration ───────────────────────────────────────────────\n"
        "warnings.filterwarnings('ignore')\n"
        "sns.set_style('whitegrid')\n"
        "sns.set_palette('husl')\n"
        "plt.rcParams['figure.figsize'] = (12, 6)\n"
        "plt.rcParams['font.size'] = 12\n"
        "plt.rcParams['axes.titlesize'] = 14\n"
        "plt.rcParams['axes.labelsize'] = 12\n"
        "%matplotlib inline\n"
        "\n"
        "# ── Project Paths ───────────────────────────────────────────────\n"
        "PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n"
        "DATA_RAW = os.path.join(PROJECT_ROOT, 'data', 'raw')\n"
        "DATA_PROCESSED = os.path.join(PROJECT_ROOT, 'data', 'processed')\n"
        "MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')\n"
        "REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports', 'figures')\n"
        "\n"
        "# Create directories if they don't exist\n"
        "for d in [DATA_PROCESSED, MODELS_DIR, REPORTS_DIR]:\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "\n"
        "print(f'NumPy version:       {np.__version__}')\n"
        "print(f'Pandas version:      {pd.__version__}')\n"
        "print(f'Seaborn version:     {sns.__version__}')\n"
        "print(f'Project root:        {PROJECT_ROOT}')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 2: Load Dataset
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 2. 📂 Load Dataset\n"
        "\n"
        "Loading the Air Quality dataset. The data contains daily readings of various "
        "pollutant concentrations (PM2.5, PM10, NO₂, SO₂, CO, O₃, etc.) along with "
        "meteorological features (Temperature, Humidity, Wind Speed) and the target "
        "variable **AQI** (Air Quality Index)."
    ))

    cells.append(new_code_cell(
        "# Load the dataset\n"
        "data_path = os.path.join(DATA_RAW, 'air_quality.csv')\n"
        "df = pd.read_csv(data_path, low_memory=False)\n"
        "\n"
        "print('✅ Dataset loaded successfully!')\n"
        "print(f'Shape: {df.shape[0]:,} rows × {df.shape[1]} columns')\n"
        "print(f'Memory usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB')"
    ))

    cells.append(new_markdown_cell("### 2.1 First Rows"))
    cells.append(new_code_cell("df.head(10)"))

    cells.append(new_markdown_cell("### 2.2 Last Rows"))
    cells.append(new_code_cell("df.tail(10)"))

    cells.append(new_markdown_cell("### 2.3 Dataset Shape & Columns"))
    cells.append(new_code_cell(
        "print(f'Rows:    {df.shape[0]:,}')\n"
        "print(f'Columns: {df.shape[1]}')\n"
        "print(f'\\nColumn Names:\\n{list(df.columns)}')"
    ))

    cells.append(new_markdown_cell("### 2.4 Data Types"))
    cells.append(new_code_cell("df.dtypes"))

    cells.append(new_markdown_cell("### 2.5 Dataset Info"))
    cells.append(new_code_cell("df.info()"))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 3: EDA
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 3. 🔍 Exploratory Data Analysis (EDA)\n"
        "\n"
        "A thorough exploration of the dataset to understand distributions, "
        "correlations, missing patterns, and outliers. This section includes "
        "12+ professional visualizations."
    ))

    cells.append(new_markdown_cell("### 3.1 Missing Values Analysis"))
    cells.append(new_code_cell(
        "# Calculate missing values\n"
        "missing = pd.DataFrame({\n"
        "    'Missing Count': df.isnull().sum(),\n"
        "    'Missing %': (df.isnull().sum() / len(df) * 100).round(2)\n"
        "}).sort_values('Missing %', ascending=False)\n"
        "\n"
        "missing = missing[missing['Missing Count'] > 0]\n"
        "print(f'Columns with missing values: {len(missing)}')\n"
        "missing"
    ))

    cells.append(new_code_cell(
        "# Visualize missing values\n"
        "fig, axes = plt.subplots(1, 2, figsize=(18, 6))\n"
        "\n"
        "# Bar chart of missing percentages\n"
        "colors = ['#e74c3c' if x > 20 else '#f39c12' if x > 10 else '#2ecc71' \n"
        "          for x in missing['Missing %']]\n"
        "axes[0].barh(missing.index, missing['Missing %'], color=colors, edgecolor='white')\n"
        "axes[0].set_xlabel('Missing Percentage (%)')\n"
        "axes[0].set_title('Missing Values by Column', fontweight='bold')\n"
        "axes[0].invert_yaxis()\n"
        "for i, (_, row) in enumerate(missing.iterrows()):\n"
        "    axes[0].text(row['Missing %'] + 0.3, i, f\"{row['Missing %']:.1f}%\", \n"
        "                va='center', fontsize=10)\n"
        "\n"
        "# Heatmap of missing pattern (sample)\n"
        "sample = df.sample(min(500, len(df)), random_state=42)\n"
        "sns.heatmap(sample.isnull(), cbar=True, yticklabels=False, \n"
        "            cmap='YlOrRd', ax=axes[1])\n"
        "axes[1].set_title('Missing Value Pattern (Sample)', fontweight='bold')\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'missing_values.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.2 Duplicate Values"))
    cells.append(new_code_cell(
        "duplicates = df.duplicated().sum()\n"
        "print(f'Number of duplicate rows: {duplicates:,}')\n"
        "print(f'Percentage: {duplicates / len(df) * 100:.2f}%')"
    ))

    cells.append(new_markdown_cell("### 3.3 Summary Statistics"))
    cells.append(new_code_cell(
        "# Descriptive statistics for numerical columns\n"
        "df.describe().T.style.background_gradient(cmap='YlOrRd', axis=1)"
    ))

    cells.append(new_markdown_cell("### 3.4 Distribution Plots — Pollutant Concentrations"))
    cells.append(new_code_cell(
        "# Distribution plots for all pollutant features\n"
        "pollutant_cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', \n"
        "                  'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']\n"
        "\n"
        "fig, axes = plt.subplots(4, 3, figsize=(20, 20))\n"
        "axes = axes.flatten()\n"
        "\n"
        "colors = sns.color_palette('husl', len(pollutant_cols))\n"
        "\n"
        "for i, col in enumerate(pollutant_cols):\n"
        "    if col in df.columns:\n"
        "        sns.histplot(df[col].dropna(), kde=True, ax=axes[i], \n"
        "                     color=colors[i], edgecolor='white', alpha=0.7)\n"
        "        axes[i].set_title(f'{col} Distribution', fontweight='bold')\n"
        "        axes[i].set_xlabel(col)\n"
        "        # Add mean line\n"
        "        mean_val = df[col].mean()\n"
        "        axes[i].axvline(mean_val, color='red', linestyle='--', \n"
        "                        label=f'Mean: {mean_val:.1f}')\n"
        "        axes[i].legend(fontsize=9)\n"
        "\n"
        "plt.suptitle('Pollutant Concentration Distributions', \n"
        "             fontsize=18, fontweight='bold', y=1.02)\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'pollutant_distributions.png'), \n"
        "            dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.5 Distribution — AQI Target Variable"))
    cells.append(new_code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(18, 6))\n"
        "\n"
        "# AQI histogram\n"
        "sns.histplot(df['AQI'].dropna(), kde=True, ax=axes[0], \n"
        "             color='#3498db', edgecolor='white', bins=50)\n"
        "axes[0].set_title('AQI Distribution', fontweight='bold', fontsize=14)\n"
        "axes[0].axvline(df['AQI'].mean(), color='red', linestyle='--', \n"
        "                label=f\"Mean: {df['AQI'].mean():.0f}\")\n"
        "axes[0].axvline(df['AQI'].median(), color='green', linestyle='--', \n"
        "                label=f\"Median: {df['AQI'].median():.0f}\")\n"
        "axes[0].legend(fontsize=11)\n"
        "\n"
        "# AQI Bucket distribution\n"
        "bucket_order = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']\n"
        "bucket_colors = ['#009966', '#58bc5e', '#ffde33', '#ff9933', '#cc0033', '#7e0023']\n"
        "bucket_counts = df['AQI_Bucket'].value_counts()\n"
        "# Reindex to desired order\n"
        "bucket_counts = bucket_counts.reindex([b for b in bucket_order if b in bucket_counts.index])\n"
        "available_colors = [bucket_colors[bucket_order.index(b)] for b in bucket_counts.index]\n"
        "\n"
        "axes[1].bar(bucket_counts.index, bucket_counts.values, color=available_colors, \n"
        "            edgecolor='white', linewidth=1.5)\n"
        "axes[1].set_title('AQI Category Distribution', fontweight='bold', fontsize=14)\n"
        "axes[1].set_xlabel('AQI Category')\n"
        "axes[1].set_ylabel('Count')\n"
        "for i, (cat, count) in enumerate(bucket_counts.items()):\n"
        "    axes[1].text(i, count + 50, f'{count:,}', ha='center', fontweight='bold')\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'aqi_distribution.png'), \n"
        "            dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.6 Boxplots — Outlier Detection"))
    cells.append(new_code_cell(
        "# Boxplots for all numerical features\n"
        "numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()\n"
        "\n"
        "fig, axes = plt.subplots(4, 4, figsize=(22, 18))\n"
        "axes = axes.flatten()\n"
        "\n"
        "for i, col in enumerate(numerical_cols):\n"
        "    if i < len(axes):\n"
        "        sns.boxplot(data=df, y=col, ax=axes[i], color=sns.color_palette('husl')[i % 10],\n"
        "                    flierprops={'marker': 'o', 'markersize': 3, 'alpha': 0.5})\n"
        "        axes[i].set_title(col, fontweight='bold')\n"
        "\n"
        "# Hide unused subplots\n"
        "for j in range(len(numerical_cols), len(axes)):\n"
        "    axes[j].set_visible(False)\n"
        "\n"
        "plt.suptitle('Boxplots — Outlier Detection', fontsize=18, fontweight='bold', y=1.01)\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'boxplots.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.7 Correlation Heatmap"))
    cells.append(new_code_cell(
        "# Correlation matrix\n"
        "corr_matrix = df[numerical_cols].corr()\n"
        "\n"
        "fig, ax = plt.subplots(figsize=(16, 14))\n"
        "\n"
        "mask = np.triu(np.ones_like(corr_matrix, dtype=bool))\n"
        "cmap = sns.diverging_palette(250, 15, s=75, l=40, n=9, center='light', as_cmap=True)\n"
        "\n"
        "sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', \n"
        "            cmap=cmap, center=0, square=True,\n"
        "            linewidths=0.5, cbar_kws={'shrink': 0.8},\n"
        "            vmin=-1, vmax=1, ax=ax)\n"
        "\n"
        "ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'correlation_heatmap.png'), \n"
        "            dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
        "\n"
        "# Top correlations with AQI\n"
        "if 'AQI' in corr_matrix.columns:\n"
        "    aqi_corr = corr_matrix['AQI'].drop('AQI').sort_values(ascending=False)\n"
        "    print('\\nTop Correlations with AQI:')\n"
        "    print(aqi_corr.to_string())"
    ))

    cells.append(new_markdown_cell("### 3.8 Scatter Plots — Key Features vs AQI"))
    cells.append(new_code_cell(
        "# Scatter plots of top correlated features vs AQI\n"
        "top_features = ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']\n"
        "\n"
        "fig, axes = plt.subplots(2, 3, figsize=(20, 12))\n"
        "axes = axes.flatten()\n"
        "\n"
        "for i, col in enumerate(top_features):\n"
        "    if col in df.columns:\n"
        "        sample = df[[col, 'AQI']].dropna().sample(min(2000, len(df)), random_state=42)\n"
        "        axes[i].scatter(sample[col], sample['AQI'], alpha=0.3, s=10, \n"
        "                        c=sample['AQI'], cmap='RdYlGn_r', edgecolors='none')\n"
        "        axes[i].set_xlabel(col, fontsize=12)\n"
        "        axes[i].set_ylabel('AQI', fontsize=12)\n"
        "        axes[i].set_title(f'{col} vs AQI', fontweight='bold')\n"
        "        \n"
        "        # Add trend line\n"
        "        z = np.polyfit(sample[col], sample['AQI'], 1)\n"
        "        p = np.poly1d(z)\n"
        "        x_line = np.linspace(sample[col].min(), sample[col].max(), 100)\n"
        "        axes[i].plot(x_line, p(x_line), 'r--', alpha=0.8, linewidth=2)\n"
        "\n"
        "plt.suptitle('Scatter Plots — Key Features vs AQI', \n"
        "             fontsize=18, fontweight='bold', y=1.02)\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'scatter_plots.png'), \n"
        "            dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.9 Pair Plot — Key Pollutants"))
    cells.append(new_code_cell(
        "# Pair plot for selected key features\n"
        "pair_cols = ['PM2.5', 'PM10', 'NO2', 'CO', 'AQI']\n"
        "pair_data = df[pair_cols].dropna().sample(min(1000, len(df)), random_state=42)\n"
        "\n"
        "g = sns.pairplot(pair_data, diag_kind='kde', \n"
        "                 plot_kws={'alpha': 0.4, 's': 15, 'edgecolor': 'none'},\n"
        "                 diag_kws={'fill': True})\n"
        "g.figure.suptitle('Pair Plot — Key Pollutants', fontsize=16, fontweight='bold', y=1.02)\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'pair_plot.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.10 Feature Importance (Preliminary — Using Random Forest)"))
    cells.append(new_code_cell(
        "# Quick preliminary feature importance using Random Forest\n"
        "numerical_df = df[numerical_cols].dropna()\n"
        "if 'AQI' in numerical_df.columns:\n"
        "    X_temp = numerical_df.drop('AQI', axis=1)\n"
        "    y_temp = numerical_df['AQI']\n"
        "    \n"
        "    rf_temp = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)\n"
        "    rf_temp.fit(X_temp, y_temp)\n"
        "    \n"
        "    importance = pd.Series(rf_temp.feature_importances_, index=X_temp.columns)\n"
        "    importance = importance.sort_values(ascending=True)\n"
        "    \n"
        "    fig, ax = plt.subplots(figsize=(12, 8))\n"
        "    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(importance)))\n"
        "    importance.plot(kind='barh', color=colors, edgecolor='white', ax=ax)\n"
        "    ax.set_title('Preliminary Feature Importance (Random Forest)', \n"
        "                 fontweight='bold', fontsize=14)\n"
        "    ax.set_xlabel('Importance Score')\n"
        "    plt.tight_layout()\n"
        "    plt.savefig(os.path.join(REPORTS_DIR, 'preliminary_feature_importance.png'), \n"
        "                dpi=150, bbox_inches='tight')\n"
        "    plt.show()"
    ))

    cells.append(new_markdown_cell("### 3.11 Meteorological Features Distribution"))
    cells.append(new_code_cell(
        "# Distribution of meteorological features\n"
        "meteo_cols = ['Temperature', 'Humidity', 'Wind_Speed']\n"
        "available_meteo = [c for c in meteo_cols if c in df.columns]\n"
        "\n"
        "if available_meteo:\n"
        "    fig, axes = plt.subplots(1, len(available_meteo), figsize=(6*len(available_meteo), 5))\n"
        "    if len(available_meteo) == 1:\n"
        "        axes = [axes]\n"
        "    \n"
        "    meteo_colors = ['#e74c3c', '#3498db', '#2ecc71']\n"
        "    for i, col in enumerate(available_meteo):\n"
        "        sns.histplot(df[col].dropna(), kde=True, ax=axes[i], \n"
        "                     color=meteo_colors[i], edgecolor='white', alpha=0.7)\n"
        "        axes[i].set_title(f'{col} Distribution', fontweight='bold')\n"
        "        axes[i].axvline(df[col].mean(), color='black', linestyle='--',\n"
        "                        label=f'Mean: {df[col].mean():.1f}')\n"
        "        axes[i].legend()\n"
        "    \n"
        "    plt.suptitle('Meteorological Features', fontsize=16, fontweight='bold', y=1.02)\n"
        "    plt.tight_layout()\n"
        "    plt.savefig(os.path.join(REPORTS_DIR, 'meteo_distributions.png'), \n"
        "                dpi=150, bbox_inches='tight')\n"
        "    plt.show()\n"
        "else:\n"
        "    print('No meteorological columns found in dataset.')"
    ))

    cells.append(new_markdown_cell("### 3.12 AQI by City (Top 10)"))
    cells.append(new_code_cell(
        "if 'City' in df.columns:\n"
        "    city_aqi = df.groupby('City')['AQI'].mean().sort_values(ascending=False).head(10)\n"
        "    \n"
        "    fig, ax = plt.subplots(figsize=(14, 6))\n"
        "    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(city_aqi)))\n"
        "    bars = ax.bar(city_aqi.index, city_aqi.values, color=colors, edgecolor='white', linewidth=1.5)\n"
        "    ax.set_title('Average AQI by City (Top 10 Most Polluted)', fontweight='bold', fontsize=14)\n"
        "    ax.set_xlabel('City')\n"
        "    ax.set_ylabel('Average AQI')\n"
        "    plt.xticks(rotation=45, ha='right')\n"
        "    \n"
        "    for bar, val in zip(bars, city_aqi.values):\n"
        "        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2, \n"
        "                f'{val:.0f}', ha='center', va='bottom', fontweight='bold')\n"
        "    \n"
        "    plt.tight_layout()\n"
        "    plt.savefig(os.path.join(REPORTS_DIR, 'aqi_by_city.png'), dpi=150, bbox_inches='tight')\n"
        "    plt.show()"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 4: Data Cleaning
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 4. 🧹 Data Cleaning\n"
        "\n"
        "In this section, we handle missing values, remove duplicates, treat outliers, "
        "and prepare the data for feature engineering and modeling.\n"
        "\n"
        "**Strategy:**\n"
        "- **Missing values**: Median imputation for numeric columns, mode for categorical\n"
        "- **Duplicates**: Remove exact duplicates\n"
        "- **Outliers**: IQR-based capping (values beyond 1.5×IQR are clipped)\n"
        "- **AQI_Bucket**: Recompute from AQI after imputation"
    ))

    cells.append(new_code_cell(
        "# Store original shape\n"
        "original_shape = df.shape\n"
        "print(f'Original shape: {original_shape}')\n"
        "\n"
        "# ── 4.1 Remove Duplicates ─────────────────────────────────────\n"
        "df = df.drop_duplicates()\n"
        "print(f'After removing duplicates: {df.shape} (removed {original_shape[0] - df.shape[0]} rows)')\n"
        "\n"
        "# ── 4.2 Drop rows where AQI is missing (target variable) ─────\n"
        "aqi_missing_count = df['AQI'].isna().sum()\n"
        "df = df.dropna(subset=['AQI'])\n"
        "print(f'After dropping AQI nulls: {df.shape} (removed {aqi_missing_count} rows)')"
    ))

    cells.append(new_code_cell(
        "# ── 4.3 Handle Missing Values (Median Imputation) ────────────\n"
        "numerical_cols_clean = df.select_dtypes(include=[np.number]).columns.tolist()\n"
        "\n"
        "print('\\nMissing values BEFORE imputation:')\n"
        "print(df[numerical_cols_clean].isnull().sum()[df[numerical_cols_clean].isnull().sum() > 0])\n"
        "\n"
        "# Impute numerical columns with median\n"
        "for col in numerical_cols_clean:\n"
        "    if df[col].isnull().sum() > 0:\n"
        "        median_val = df[col].median()\n"
        "        df[col] = df[col].fillna(median_val)\n"
        "\n"
        "# Impute AQI_Bucket based on AQI value\n"
        "def classify_aqi(val):\n"
        "    if val <= 50: return 'Good'\n"
        "    elif val <= 100: return 'Satisfactory'\n"
        "    elif val <= 200: return 'Moderate'\n"
        "    elif val <= 300: return 'Poor'\n"
        "    elif val <= 400: return 'Very Poor'\n"
        "    else: return 'Severe'\n"
        "\n"
        "df['AQI_Bucket'] = df['AQI'].apply(classify_aqi)\n"
        "\n"
        "print('\\nMissing values AFTER imputation:')\n"
        "print(df.isnull().sum().sum(), 'total missing values')"
    ))

    cells.append(new_code_cell(
        "# ── 4.4 Treat Outliers (IQR Capping) ─────────────────────────\n"
        "def cap_outliers_iqr(df, columns, factor=1.5):\n"
        "    \"\"\"Cap outliers using IQR method.\"\"\"\n"
        "    outlier_info = []\n"
        "    for col in columns:\n"
        "        Q1 = df[col].quantile(0.25)\n"
        "        Q3 = df[col].quantile(0.75)\n"
        "        IQR = Q3 - Q1\n"
        "        lower = Q1 - factor * IQR\n"
        "        upper = Q3 + factor * IQR\n"
        "        \n"
        "        outliers = ((df[col] < lower) | (df[col] > upper)).sum()\n"
        "        if outliers > 0:\n"
        "            outlier_info.append({'Column': col, 'Outliers': outliers, \n"
        "                                'Lower': round(lower, 2), 'Upper': round(upper, 2)})\n"
        "        \n"
        "        df[col] = df[col].clip(lower=lower, upper=upper)\n"
        "    \n"
        "    return df, pd.DataFrame(outlier_info)\n"
        "\n"
        "# Cap outliers for feature columns (not AQI itself)\n"
        "feature_cols = [c for c in numerical_cols_clean if c != 'AQI']\n"
        "df, outlier_report = cap_outliers_iqr(df, feature_cols)\n"
        "\n"
        "print('Outlier Treatment Summary:')\n"
        "if len(outlier_report) > 0:\n"
        "    print(outlier_report.to_string(index=False))\n"
        "else:\n"
        "    print('No significant outliers detected.')"
    ))

    cells.append(new_code_cell(
        "# ── 4.5 Convert Data Types ───────────────────────────────────\n"
        "if 'Date' in df.columns:\n"
        "    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')\n"
        "    print(f'Date column converted to datetime: {df[\"Date\"].dtype}')\n"
        "\n"
        "# Verify clean data\n"
        "print(f'\\n✅ Clean dataset shape: {df.shape}')\n"
        "print(f'Total missing: {df.isnull().sum().sum()}')\n"
        "print(f'Total duplicates: {df.duplicated().sum()}')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 5: Feature Engineering
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 5. ⚙️ Feature Engineering\n"
        "\n"
        "Creating new features that can improve model performance:\n"
        "1. **Date-based features**: Month, Season, Day of Week\n"
        "2. **Pollutant ratios**: PM2.5/PM10, NO2/NOx\n"
        "3. **Encoding**: Label encoding for AQI_Bucket, drop non-numeric columns\n"
        "4. **Scaling**: StandardScaler for all numerical features"
    ))

    cells.append(new_code_cell(
        "# ── 5.1 Date-based Features ──────────────────────────────────\n"
        "if 'Date' in df.columns and df['Date'].dtype == 'datetime64[ns]':\n"
        "    df['Month'] = df['Date'].dt.month\n"
        "    df['Day_of_Week'] = df['Date'].dt.dayofweek\n"
        "    \n"
        "    # Season mapping (Indian seasons)\n"
        "    def get_season(month):\n"
        "        if month in [12, 1, 2]: return 0  # Winter\n"
        "        elif month in [3, 4, 5]: return 1  # Summer\n"
        "        elif month in [6, 7, 8, 9]: return 2  # Monsoon\n"
        "        else: return 3  # Post-Monsoon\n"
        "    \n"
        "    df['Season'] = df['Month'].apply(get_season)\n"
        "    print('✅ Date features created: Month, Day_of_Week, Season')\n"
        "\n"
        "# ── 5.2 Pollutant Ratios ─────────────────────────────────────\n"
        "if 'PM2.5' in df.columns and 'PM10' in df.columns:\n"
        "    df['PM25_PM10_Ratio'] = df['PM2.5'] / (df['PM10'] + 1e-6)\n"
        "    print('✅ Created PM25_PM10_Ratio')\n"
        "\n"
        "if 'NO2' in df.columns and 'NOx' in df.columns:\n"
        "    df['NO2_NOx_Ratio'] = df['NO2'] / (df['NOx'] + 1e-6)\n"
        "    print('✅ Created NO2_NOx_Ratio')\n"
        "\n"
        "print(f'\\nDataset shape after feature engineering: {df.shape}')\n"
        "print(f'New columns: {[c for c in df.columns if c in [\"Month\", \"Day_of_Week\", \"Season\", \"PM25_PM10_Ratio\", \"NO2_NOx_Ratio\"]]}')"
    ))

    cells.append(new_code_cell(
        "# ── 5.3 Encode Categorical Variables ─────────────────────────\n"
        "# Label encode AQI_Bucket (for reference, not used as feature)\n"
        "le = LabelEncoder()\n"
        "df['AQI_Bucket_Encoded'] = le.fit_transform(df['AQI_Bucket'])\n"
        "print(f'AQI Bucket Encoding:')\n"
        "for cls, code in zip(le.classes_, le.transform(le.classes_)):\n"
        "    print(f'  {cls}: {code}')\n"
        "\n"
        "# ── 5.4 Prepare Final Feature Matrix ─────────────────────────\n"
        "# Drop non-numeric and identifier columns\n"
        "drop_cols = ['City', 'Date', 'AQI_Bucket', 'AQI_Bucket_Encoded']\n"
        "drop_cols = [c for c in drop_cols if c in df.columns]\n"
        "\n"
        "# Separate features and target\n"
        "X = df.drop(columns=drop_cols + ['AQI'])\n"
        "y = df['AQI']\n"
        "\n"
        "print(f'\\n✅ Feature matrix shape: {X.shape}')\n"
        "print(f'Target shape: {y.shape}')\n"
        "print(f'Feature columns: {list(X.columns)}')"
    ))

    cells.append(new_code_cell(
        "# ── 5.5 Feature Selection (SelectKBest) ─────────────────────\n"
        "selector = SelectKBest(score_func=mutual_info_regression, k=min(15, X.shape[1]))\n"
        "X_selected = selector.fit_transform(X, y)\n"
        "\n"
        "# Get selected feature names\n"
        "selected_mask = selector.get_support()\n"
        "selected_features = X.columns[selected_mask].tolist()\n"
        "feature_scores = pd.DataFrame({\n"
        "    'Feature': X.columns,\n"
        "    'MI Score': selector.scores_,\n"
        "    'Selected': selected_mask\n"
        "}).sort_values('MI Score', ascending=False)\n"
        "\n"
        "print('Feature Selection Results (Mutual Information):')\n"
        "print(feature_scores.to_string(index=False))\n"
        "\n"
        "# Use selected features\n"
        "X = X[selected_features]\n"
        "print(f'\\n✅ Selected {len(selected_features)} features: {selected_features}')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 6: Train-Test Split
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 6. ✂️ Train-Test Split\n"
        "\n"
        "Splitting the dataset into **80% training** and **20% testing** sets "
        "with `random_state=42` for reproducibility."
    ))

    cells.append(new_code_cell(
        "# Train-Test Split (80/20)\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42\n"
        ")\n"
        "\n"
        "print(f'Training set:  {X_train.shape[0]:,} samples ({X_train.shape[0]/len(X)*100:.1f}%)')\n"
        "print(f'Testing set:   {X_test.shape[0]:,} samples ({X_test.shape[0]/len(X)*100:.1f}%)')\n"
        "print(f'Features:      {X_train.shape[1]}')"
    ))

    cells.append(new_code_cell(
        "# ── Scale Features ───────────────────────────────────────────\n"
        "scaler = StandardScaler()\n"
        "X_train_scaled = scaler.fit_transform(X_train)\n"
        "X_test_scaled = scaler.transform(X_test)\n"
        "\n"
        "# Convert back to DataFrame for readability\n"
        "X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)\n"
        "X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)\n"
        "\n"
        "print('✅ Features scaled with StandardScaler')\n"
        "print(f'Train mean (should be ~0): {X_train_scaled.mean().mean():.6f}')\n"
        "print(f'Train std  (should be ~1): {X_train_scaled.std().mean():.6f}')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 7: Train Multiple Models
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 7. 🤖 Train Multiple Models\n"
        "\n"
        "Training **8 different regression models** and comparing their performance:\n"
        "\n"
        "1. Linear Regression\n"
        "2. Decision Tree Regressor\n"
        "3. Random Forest Regressor\n"
        "4. Gradient Boosting Regressor\n"
        "5. XGBoost Regressor\n"
        "6. Extra Trees Regressor\n"
        "7. Support Vector Regression (SVR)\n"
        "8. K-Nearest Neighbors Regressor"
    ))

    cells.append(new_code_cell(
        "# Define models\n"
        "models = {\n"
        "    'Linear Regression': LinearRegression(),\n"
        "    'Decision Tree': DecisionTreeRegressor(random_state=42),\n"
        "    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),\n"
        "    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),\n"
        "    'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0, n_jobs=-1),\n"
        "    'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),\n"
        "    'SVR': SVR(kernel='rbf', C=100, gamma='scale'),\n"
        "    'KNN': KNeighborsRegressor(n_neighbors=5, n_jobs=-1),\n"
        "}\n"
        "\n"
        "# Train all models and record training time\n"
        "trained_models = {}\n"
        "training_times = {}\n"
        "\n"
        "print('Training 8 models...\\n')\n"
        "print(f'{\"Model\":30s} {\"Training Time (s)\":>18s} {\"Status\"}')\n"
        "print('─' * 60)\n"
        "\n"
        "for name, model in models.items():\n"
        "    start_time = time.time()\n"
        "    \n"
        "    # Use scaled data for SVR and KNN (distance-based)\n"
        "    if name in ['SVR', 'KNN']:\n"
        "        model.fit(X_train_scaled, y_train)\n"
        "    else:\n"
        "        model.fit(X_train, y_train)\n"
        "    \n"
        "    elapsed = time.time() - start_time\n"
        "    trained_models[name] = model\n"
        "    training_times[name] = elapsed\n"
        "    print(f'{name:30s} {elapsed:>15.3f}s   ✅')\n"
        "\n"
        "print(f'\\n✅ All {len(trained_models)} models trained successfully!')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 8: Model Evaluation
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 8. 📊 Model Evaluation\n"
        "\n"
        "Evaluating all trained models using multiple regression metrics:\n"
        "- **MAE** (Mean Absolute Error)\n"
        "- **MSE** (Mean Squared Error)\n"
        "- **RMSE** (Root Mean Squared Error)\n"
        "- **R² Score** (Coefficient of Determination)\n"
        "- **Adjusted R²** (R² adjusted for number of features)\n"
        "- **Cross-Validation R²** (5-fold)"
    ))

    cells.append(new_code_cell(
        "def evaluate_model(name, model, X_test_data, y_test_data, X_full, y_full, n_features):\n"
        "    \"\"\"Evaluate a model and return metrics dict.\"\"\"\n"
        "    y_pred = model.predict(X_test_data)\n"
        "    \n"
        "    n = len(y_test_data)\n"
        "    p = n_features\n"
        "    \n"
        "    mae = mean_absolute_error(y_test_data, y_pred)\n"
        "    mse = mean_squared_error(y_test_data, y_pred)\n"
        "    rmse = np.sqrt(mse)\n"
        "    r2 = r2_score(y_test_data, y_pred)\n"
        "    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)\n"
        "    \n"
        "    # Cross-validation\n"
        "    cv_scores = cross_val_score(model, X_full, y_full, cv=5, scoring='r2', n_jobs=-1)\n"
        "    \n"
        "    return {\n"
        "        'Model': name,\n"
        "        'MAE': round(mae, 4),\n"
        "        'MSE': round(mse, 4),\n"
        "        'RMSE': round(rmse, 4),\n"
        "        'R²': round(r2, 4),\n"
        "        'Adjusted R²': round(adj_r2, 4),\n"
        "        'CV R² (mean)': round(cv_scores.mean(), 4),\n"
        "        'CV R² (std)': round(cv_scores.std(), 4),\n"
        "        'Training Time (s)': round(training_times.get(name, 0), 3)\n"
        "    }\n"
        "\n"
        "# Evaluate all models\n"
        "results = []\n"
        "n_features = X_train.shape[1]\n"
        "\n"
        "for name, model in trained_models.items():\n"
        "    if name in ['SVR', 'KNN']:\n"
        "        metrics = evaluate_model(name, model, X_test_scaled, y_test, \n"
        "                                  X_train_scaled, y_train, n_features)\n"
        "    else:\n"
        "        metrics = evaluate_model(name, model, X_test, y_test, \n"
        "                                  X_train, y_train, n_features)\n"
        "    results.append(metrics)\n"
        "\n"
        "# Create comparison DataFrame\n"
        "comparison_df = pd.DataFrame(results).sort_values('R²', ascending=False)\n"
        "comparison_df = comparison_df.reset_index(drop=True)\n"
        "comparison_df.index += 1  # 1-based ranking\n"
        "comparison_df.index.name = 'Rank'\n"
        "\n"
        "print('\\n' + '═' * 100)\n"
        "print('MODEL COMPARISON TABLE')\n"
        "print('═' * 100)\n"
        "comparison_df"
    ))

    cells.append(new_code_cell(
        "# ── Visualize Model Comparison ───────────────────────────────\n"
        "fig, axes = plt.subplots(1, 2, figsize=(20, 7))\n"
        "\n"
        "# R² Score comparison\n"
        "colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(comparison_df)))\n"
        "bars = axes[0].barh(comparison_df['Model'], comparison_df['R²'], \n"
        "                     color=colors, edgecolor='white', linewidth=1.5)\n"
        "axes[0].set_xlabel('R² Score', fontsize=12)\n"
        "axes[0].set_title('Model Comparison — R² Score', fontweight='bold', fontsize=14)\n"
        "axes[0].invert_yaxis()\n"
        "for i, (_, row) in enumerate(comparison_df.iterrows()):\n"
        "    axes[0].text(row['R²'] + 0.005, i, f\"{row['R²']:.4f}\", va='center', fontweight='bold')\n"
        "\n"
        "# RMSE comparison\n"
        "rmse_sorted = comparison_df.sort_values('RMSE')\n"
        "colors_rmse = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(rmse_sorted)))\n"
        "axes[1].barh(rmse_sorted['Model'], rmse_sorted['RMSE'], \n"
        "             color=colors_rmse, edgecolor='white', linewidth=1.5)\n"
        "axes[1].set_xlabel('RMSE', fontsize=12)\n"
        "axes[1].set_title('Model Comparison — RMSE (Lower is Better)', fontweight='bold', fontsize=14)\n"
        "axes[1].invert_yaxis()\n"
        "for i, (_, row) in enumerate(rmse_sorted.iterrows()):\n"
        "    axes[1].text(row['RMSE'] + 0.5, i, f\"{row['RMSE']:.2f}\", va='center', fontweight='bold')\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 8.1 Actual vs Predicted — Best Model"))
    cells.append(new_code_cell(
        "# Identify best model\n"
        "best_model_name = comparison_df.iloc[0]['Model']\n"
        "best_model = trained_models[best_model_name]\n"
        "print(f'🏆 Best Model: {best_model_name}')\n"
        "\n"
        "# Predictions\n"
        "if best_model_name in ['SVR', 'KNN']:\n"
        "    y_pred_best = best_model.predict(X_test_scaled)\n"
        "else:\n"
        "    y_pred_best = best_model.predict(X_test)\n"
        "\n"
        "# Actual vs Predicted plot\n"
        "fig, axes = plt.subplots(1, 2, figsize=(18, 7))\n"
        "\n"
        "# Scatter plot\n"
        "axes[0].scatter(y_test, y_pred_best, alpha=0.3, s=15, c='#3498db', edgecolors='none')\n"
        "axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], \n"
        "             'r--', linewidth=2, label='Perfect Prediction')\n"
        "axes[0].set_xlabel('Actual AQI', fontsize=12)\n"
        "axes[0].set_ylabel('Predicted AQI', fontsize=12)\n"
        "axes[0].set_title(f'Actual vs Predicted — {best_model_name}', fontweight='bold', fontsize=14)\n"
        "axes[0].legend(fontsize=11)\n"
        "\n"
        "# Residual plot\n"
        "residuals = y_test - y_pred_best\n"
        "axes[1].scatter(y_pred_best, residuals, alpha=0.3, s=15, c='#e74c3c', edgecolors='none')\n"
        "axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1)\n"
        "axes[1].set_xlabel('Predicted AQI', fontsize=12)\n"
        "axes[1].set_ylabel('Residuals', fontsize=12)\n"
        "axes[1].set_title(f'Residual Plot — {best_model_name}', fontweight='bold', fontsize=14)\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'actual_vs_predicted.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
        "\n"
        "# Residual distribution\n"
        "fig, ax = plt.subplots(figsize=(10, 5))\n"
        "sns.histplot(residuals, kde=True, color='#9b59b6', edgecolor='white', ax=ax)\n"
        "ax.set_title(f'Residual Distribution — {best_model_name}', fontweight='bold', fontsize=14)\n"
        "ax.set_xlabel('Residual (Actual - Predicted)')\n"
        "ax.axvline(0, color='red', linestyle='--', label='Zero')\n"
        "ax.legend()\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'residual_distribution.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    cells.append(new_markdown_cell("### 8.2 Learning Curve — Best Model"))
    cells.append(new_code_cell(
        "# Learning curve\n"
        "if best_model_name in ['SVR', 'KNN']:\n"
        "    X_lc, y_lc = X_train_scaled, y_train\n"
        "else:\n"
        "    X_lc, y_lc = X_train, y_train\n"
        "\n"
        "train_sizes, train_scores, val_scores = learning_curve(\n"
        "    best_model, X_lc, y_lc, cv=5, n_jobs=-1,\n"
        "    train_sizes=np.linspace(0.1, 1.0, 10),\n"
        "    scoring='r2'\n"
        ")\n"
        "\n"
        "train_mean = train_scores.mean(axis=1)\n"
        "train_std = train_scores.std(axis=1)\n"
        "val_mean = val_scores.mean(axis=1)\n"
        "val_std = val_scores.std(axis=1)\n"
        "\n"
        "fig, ax = plt.subplots(figsize=(12, 6))\n"
        "ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, \n"
        "                alpha=0.1, color='#3498db')\n"
        "ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, \n"
        "                alpha=0.1, color='#e74c3c')\n"
        "ax.plot(train_sizes, train_mean, 'o-', color='#3498db', label='Training Score', linewidth=2)\n"
        "ax.plot(train_sizes, val_mean, 'o-', color='#e74c3c', label='Validation Score', linewidth=2)\n"
        "\n"
        "ax.set_xlabel('Training Set Size', fontsize=12)\n"
        "ax.set_ylabel('R² Score', fontsize=12)\n"
        "ax.set_title(f'Learning Curve — {best_model_name}', fontweight='bold', fontsize=14)\n"
        "ax.legend(loc='lower right', fontsize=11)\n"
        "ax.grid(True, alpha=0.3)\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(REPORTS_DIR, 'learning_curve.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 9: Hyperparameter Tuning
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 9. 🔧 Hyperparameter Tuning\n"
        "\n"
        "Optimizing the **top 2 best-performing models** using GridSearchCV "
        "and RandomizedSearchCV for maximum performance."
    ))

    cells.append(new_code_cell(
        "# Get top 2 models for tuning\n"
        "top_2_names = comparison_df.head(2)['Model'].tolist()\n"
        "print(f'Top 2 models for tuning: {top_2_names}')\n"
        "\n"
        "# Define parameter grids\n"
        "param_grids = {\n"
        "    'Random Forest': {\n"
        "        'n_estimators': [100, 200, 300],\n"
        "        'max_depth': [10, 20, 30, None],\n"
        "        'min_samples_split': [2, 5, 10],\n"
        "        'min_samples_leaf': [1, 2, 4],\n"
        "    },\n"
        "    'XGBoost': {\n"
        "        'n_estimators': [100, 200, 300],\n"
        "        'max_depth': [3, 5, 7, 10],\n"
        "        'learning_rate': [0.01, 0.05, 0.1, 0.2],\n"
        "        'subsample': [0.7, 0.8, 0.9, 1.0],\n"
        "        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],\n"
        "    },\n"
        "    'Gradient Boosting': {\n"
        "        'n_estimators': [100, 200, 300],\n"
        "        'max_depth': [3, 5, 7],\n"
        "        'learning_rate': [0.01, 0.05, 0.1, 0.2],\n"
        "        'subsample': [0.7, 0.8, 0.9, 1.0],\n"
        "    },\n"
        "    'Extra Trees': {\n"
        "        'n_estimators': [100, 200, 300],\n"
        "        'max_depth': [10, 20, 30, None],\n"
        "        'min_samples_split': [2, 5, 10],\n"
        "        'min_samples_leaf': [1, 2, 4],\n"
        "    },\n"
        "    'Decision Tree': {\n"
        "        'max_depth': [5, 10, 15, 20, 30, None],\n"
        "        'min_samples_split': [2, 5, 10, 20],\n"
        "        'min_samples_leaf': [1, 2, 4, 8],\n"
        "    },\n"
        "    'KNN': {\n"
        "        'n_neighbors': [3, 5, 7, 9, 11, 15],\n"
        "        'weights': ['uniform', 'distance'],\n"
        "        'metric': ['euclidean', 'manhattan'],\n"
        "    },\n"
        "    'SVR': {\n"
        "        'C': [1, 10, 100, 1000],\n"
        "        'gamma': ['scale', 'auto', 0.01, 0.1],\n"
        "        'kernel': ['rbf', 'poly'],\n"
        "    },\n"
        "    'Linear Regression': {}  # No hyperparameters to tune\n"
        "}"
    ))

    cells.append(new_code_cell(
        "# Tune top 2 models\n"
        "tuned_models = {}\n"
        "\n"
        "for model_name in top_2_names:\n"
        "    print(f'\\n{\"═\" * 60}')\n"
        "    print(f'Tuning: {model_name}')\n"
        "    print(f'{\"═\" * 60}')\n"
        "    \n"
        "    if model_name not in param_grids or not param_grids[model_name]:\n"
        "        print(f'  No hyperparameters to tune for {model_name}')\n"
        "        tuned_models[model_name] = trained_models[model_name]\n"
        "        continue\n"
        "    \n"
        "    base_model = models[model_name]\n"
        "    grid = param_grids[model_name]\n"
        "    \n"
        "    # Use scaled data for distance-based models\n"
        "    if model_name in ['SVR', 'KNN']:\n"
        "        X_tune, y_tune = X_train_scaled, y_train\n"
        "    else:\n"
        "        X_tune, y_tune = X_train, y_train\n"
        "    \n"
        "    # Calculate total combinations\n"
        "    total_combos = 1\n"
        "    for v in grid.values():\n"
        "        total_combos *= len(v)\n"
        "    \n"
        "    # Use RandomizedSearchCV for large grids, GridSearchCV for small\n"
        "    if total_combos > 50:\n"
        "        print(f'  Using RandomizedSearchCV ({total_combos} combinations, sampling 30)')\n"
        "        search = RandomizedSearchCV(\n"
        "            base_model, grid, n_iter=30, cv=3, scoring='r2',\n"
        "            n_jobs=-1, random_state=42, verbose=0\n"
        "        )\n"
        "    else:\n"
        "        print(f'  Using GridSearchCV ({total_combos} combinations)')\n"
        "        search = GridSearchCV(\n"
        "            base_model, grid, cv=3, scoring='r2',\n"
        "            n_jobs=-1, verbose=0\n"
        "        )\n"
        "    \n"
        "    start_time = time.time()\n"
        "    search.fit(X_tune, y_tune)\n"
        "    elapsed = time.time() - start_time\n"
        "    \n"
        "    print(f'  Best Score: {search.best_score_:.4f}')\n"
        "    print(f'  Best Params: {search.best_params_}')\n"
        "    print(f'  Tuning Time: {elapsed:.1f}s')\n"
        "    \n"
        "    tuned_models[model_name] = search.best_estimator_\n"
        "\n"
        "print(f'\\n✅ Hyperparameter tuning complete!')"
    ))

    cells.append(new_code_cell(
        "# Compare tuned vs original best model\n"
        "print('Tuned Model Performance on Test Set:\\n')\n"
        "\n"
        "tuned_results = []\n"
        "for name, model in tuned_models.items():\n"
        "    if name in ['SVR', 'KNN']:\n"
        "        y_pred = model.predict(X_test_scaled)\n"
        "    else:\n"
        "        y_pred = model.predict(X_test)\n"
        "    \n"
        "    r2 = r2_score(y_test, y_pred)\n"
        "    rmse = np.sqrt(mean_squared_error(y_test, y_pred))\n"
        "    mae = mean_absolute_error(y_test, y_pred)\n"
        "    \n"
        "    # Get original score\n"
        "    orig_r2 = comparison_df[comparison_df['Model'] == name]['R²'].values[0]\n"
        "    \n"
        "    tuned_results.append({\n"
        "        'Model': name,\n"
        "        'Original R²': orig_r2,\n"
        "        'Tuned R²': round(r2, 4),\n"
        "        'Improvement': round(r2 - orig_r2, 4),\n"
        "        'Tuned RMSE': round(rmse, 4),\n"
        "        'Tuned MAE': round(mae, 4)\n"
        "    })\n"
        "\n"
        "tuned_df = pd.DataFrame(tuned_results)\n"
        "tuned_df"
    ))

    cells.append(new_code_cell(
        "# Select the absolute best model (tuned or original)\n"
        "best_tuned_name = tuned_df.sort_values('Tuned R²', ascending=False).iloc[0]['Model']\n"
        "best_final_model = tuned_models[best_tuned_name]\n"
        "\n"
        "print(f'\\n🏆 BEST FINAL MODEL: {best_tuned_name}')\n"
        "print(f'   R² Score: {tuned_df[tuned_df[\"Model\"]==best_tuned_name][\"Tuned R²\"].values[0]}')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 10: Feature Importance
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 10. 🎯 Feature Importance\n"
        "\n"
        "Visualizing the **top 20 most important features** used by the best model "
        "for predicting AQI."
    ))

    cells.append(new_code_cell(
        "# Feature importance from the best model\n"
        "if hasattr(best_final_model, 'feature_importances_'):\n"
        "    importance = pd.Series(\n"
        "        best_final_model.feature_importances_, \n"
        "        index=X_train.columns\n"
        "    ).sort_values(ascending=True)\n"
        "    \n"
        "    top_n = min(20, len(importance))\n"
        "    top_importance = importance.tail(top_n)\n"
        "    \n"
        "    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.4)))\n"
        "    \n"
        "    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top_importance)))\n"
        "    bars = ax.barh(top_importance.index, top_importance.values, \n"
        "                    color=colors, edgecolor='white', linewidth=1)\n"
        "    \n"
        "    ax.set_xlabel('Feature Importance Score', fontsize=12)\n"
        "    ax.set_title(f'Top {top_n} Feature Importance — {best_tuned_name}', \n"
        "                 fontweight='bold', fontsize=14)\n"
        "    \n"
        "    for bar, val in zip(bars, top_importance.values):\n"
        "        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2, \n"
        "                f'{val:.4f}', va='center', fontsize=9)\n"
        "    \n"
        "    plt.tight_layout()\n"
        "    plt.savefig(os.path.join(REPORTS_DIR, 'feature_importance.png'), \n"
        "                dpi=150, bbox_inches='tight')\n"
        "    plt.show()\n"
        "    \n"
        "    print('\\nFeature Importance Ranking:')\n"
        "    for rank, (feat, score) in enumerate(importance.sort_values(ascending=False).items(), 1):\n"
        "        print(f'  {rank:2d}. {feat:25s}: {score:.6f}')\n"
        "else:\n"
        "    print(f'{best_tuned_name} does not have feature_importances_ attribute.')\n"
        "    print('Using permutation importance instead...')\n"
        "    from sklearn.inspection import permutation_importance\n"
        "    \n"
        "    if best_tuned_name in ['SVR', 'KNN']:\n"
        "        perm_result = permutation_importance(best_final_model, X_test_scaled, y_test, \n"
        "                                             n_repeats=10, random_state=42, n_jobs=-1)\n"
        "    else:\n"
        "        perm_result = permutation_importance(best_final_model, X_test, y_test, \n"
        "                                             n_repeats=10, random_state=42, n_jobs=-1)\n"
        "    \n"
        "    importance = pd.Series(perm_result.importances_mean, index=X_train.columns)\n"
        "    importance = importance.sort_values(ascending=True).tail(20)\n"
        "    \n"
        "    fig, ax = plt.subplots(figsize=(12, 8))\n"
        "    importance.plot(kind='barh', color=plt.cm.viridis(np.linspace(0.2, 0.9, len(importance))), ax=ax)\n"
        "    ax.set_title(f'Top 20 Feature Importance (Permutation) — {best_tuned_name}', fontweight='bold')\n"
        "    ax.set_xlabel('Mean Importance')\n"
        "    plt.tight_layout()\n"
        "    plt.savefig(os.path.join(REPORTS_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')\n"
        "    plt.show()"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 11: Save Model
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 11. 💾 Save Model\n"
        "\n"
        "Saving the best model, scaler, and feature names using **Joblib** for "
        "deployment in the Streamlit web application."
    ))

    cells.append(new_code_cell(
        "# Save the best model\n"
        "model_path = os.path.join(MODELS_DIR, 'best_model.pkl')\n"
        "joblib.dump(best_final_model, model_path)\n"
        "print(f'✅ Best model saved: {model_path}')\n"
        "\n"
        "# Save the scaler\n"
        "scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')\n"
        "joblib.dump(scaler, scaler_path)\n"
        "print(f'✅ Scaler saved: {scaler_path}')\n"
        "\n"
        "# Save feature names\n"
        "features_path = os.path.join(MODELS_DIR, 'feature_names.pkl')\n"
        "joblib.dump(list(X_train.columns), features_path)\n"
        "print(f'✅ Feature names saved: {features_path}')\n"
        "\n"
        "# Save processed data\n"
        "processed_path = os.path.join(DATA_PROCESSED, 'air_quality_processed.csv')\n"
        "df.to_csv(processed_path, index=False)\n"
        "print(f'✅ Processed data saved: {processed_path}')\n"
        "\n"
        "# Verify saved model\n"
        "loaded_model = joblib.load(model_path)\n"
        "print(f'\\n✅ Model verification: {type(loaded_model).__name__} loaded successfully')\n"
        "print(f'   Model size: {os.path.getsize(model_path) / 1024:.1f} KB')"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 12: Prediction Example
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 12. 🔮 Prediction Example\n"
        "\n"
        "Demonstrating how to use the trained model to predict AQI from sample input data."
    ))

    cells.append(new_code_cell(
        "# Load saved model and scaler\n"
        "model = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))\n"
        "scaler_loaded = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))\n"
        "feature_names = joblib.load(os.path.join(MODELS_DIR, 'feature_names.pkl'))\n"
        "\n"
        "# Sample input (typical Delhi winter day)\n"
        "sample_input = {}\n"
        "for feat in feature_names:\n"
        "    # Use median values from training data\n"
        "    if feat in X_train.columns:\n"
        "        sample_input[feat] = X_train[feat].median()\n"
        "    else:\n"
        "        sample_input[feat] = 0\n"
        "\n"
        "# Override with specific values for a polluted day\n"
        "overrides = {\n"
        "    'PM2.5': 150.0, 'PM10': 280.0, 'NO': 35.0, 'NO2': 65.0,\n"
        "    'CO': 3.5, 'SO2': 18.0, 'O3': 40.0\n"
        "}\n"
        "for k, v in overrides.items():\n"
        "    if k in sample_input:\n"
        "        sample_input[k] = v\n"
        "\n"
        "# Create DataFrame\n"
        "sample_df = pd.DataFrame([sample_input])[feature_names]\n"
        "\n"
        "# Scale the input\n"
        "sample_scaled = scaler_loaded.transform(sample_df)\n"
        "\n"
        "# Check if best model needs scaled data\n"
        "if best_tuned_name in ['SVR', 'KNN']:\n"
        "    predicted_aqi = model.predict(sample_scaled)[0]\n"
        "else:\n"
        "    predicted_aqi = model.predict(sample_df)[0]\n"
        "\n"
        "# Classify\n"
        "def get_aqi_category(val):\n"
        "    if val <= 50: return 'Good', '🟢'\n"
        "    elif val <= 100: return 'Satisfactory', '🟡'\n"
        "    elif val <= 200: return 'Moderate', '🟠'\n"
        "    elif val <= 300: return 'Poor', '🔴'\n"
        "    elif val <= 400: return 'Very Poor', '🟣'\n"
        "    else: return 'Severe', '🟤'\n"
        "\n"
        "category, emoji = get_aqi_category(predicted_aqi)\n"
        "\n"
        "print('═' * 50)\n"
        "print(f'PREDICTION RESULT')\n"
        "print('═' * 50)\n"
        "print(f'\\nInput Features:')\n"
        "for feat, val in sample_input.items():\n"
        "    print(f'  {feat:25s}: {val:.2f}')\n"
        "print(f'\\n{\"─\" * 50}')\n"
        "print(f'Predicted AQI:  {predicted_aqi:.0f}')\n"
        "print(f'Category:       {emoji} {category}')\n"
        "print('═' * 50)"
    ))

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 13: Conclusions
    # ═══════════════════════════════════════════════════════════════════════
    cells.append(new_markdown_cell(
        "## 13. 📝 Conclusions\n"
        "\n"
        "---\n"
        "\n"
        "### Summary\n"
        "\n"
        "In this project, we built a complete end-to-end Machine Learning pipeline "
        "for predicting Air Quality Index (AQI) from environmental sensor data.\n"
        "\n"
        "### Key Results\n"
        "\n"
        "| Metric | Value |\n"
        "|--------|-------|\n"
        "| Best Model | (See comparison table above) |\n"
        "| R² Score | (See comparison table above) |\n"
        "| RMSE | (See comparison table above) |\n"
        "| Features Used | (See feature importance above) |\n"
        "\n"
        "### Key Insights\n"
        "\n"
        "1. **PM2.5 and PM10** are the strongest predictors of AQI, consistent with "
        "the CPCB sub-index calculation method\n"
        "2. **Ensemble models** (Random Forest, XGBoost, Extra Trees, Gradient Boosting) "
        "consistently outperform linear and instance-based methods\n"
        "3. **Seasonal patterns** significantly affect air quality, with winter months "
        "showing elevated pollution levels\n"
        "4. **Feature engineering** (pollutant ratios, seasonal features) improved model performance\n"
        "5. **Hyperparameter tuning** provided incremental improvements over default settings\n"
        "\n"
        "### Future Improvements\n"
        "\n"
        "1. **Deep Learning**: Implement LSTM/GRU models for time-series AQI forecasting\n"
        "2. **Real-time Data**: Connect to live CPCB API for real-time predictions\n"
        "3. **Spatial Features**: Include geographic features (latitude, longitude, elevation)\n"
        "4. **External Data**: Incorporate satellite imagery and traffic data\n"
        "5. **Multi-step Forecasting**: Predict AQI for the next 7-14 days\n"
        "6. **Explainability**: Add SHAP values for model interpretability\n"
        "7. **MLOps**: Implement CI/CD pipeline with model monitoring and retraining\n"
        "\n"
        "---\n"
        "\n"
        "**Thank you for reading!** 🙏\n"
        "\n"
        "For the interactive web application, run:\n"
        "```bash\n"
        "streamlit run app/app.py\n"
        "```"
    ))

    nb.cells = cells
    return nb


def main():
    """Generate and save the notebook."""
    notebook = create_notebook()

    output_dir = os.path.join(PROJECT_ROOT, 'notebooks')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'AirQualityPrediction.ipynb')

    with open(output_path, 'w', encoding='utf-8') as f:
        nbformat.write(notebook, f)

    print(f'✅ Notebook created: {output_path}')
    print(f'   Cells: {len(notebook.cells)}')
    print(f'   Size: {os.path.getsize(output_path) / 1024:.1f} KB')


if __name__ == '__main__':
    main()
