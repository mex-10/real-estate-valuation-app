# BMDS2003 Data Science Project: Real Estate Valuation

## 📌 Project Overview
This project applies the CRISP-DM methodology to predict real estate prices in the Sindian District of New Taipei City, Taiwan. Using the UCI Real Estate Valuation dataset (414 records), the project involves exploratory data analysis, data preprocessing, individual machine learning regression models, and a statistical inference task. Finally, the best-performing models are deployed via a Streamlit web application.

## ⚙️ Prerequisites & Installation
To execute this pipeline, ensure Python 3.8+ is installed. 
1. Extract the ZIP folder and navigate to the project root directory.
2. (Optional) Create a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. Install the exact required dependencies:
   ```
   pip install -r requirements.txt
   ```

## 🚀 Step-by-Step Execution Pipeline
The notebooks are designed to be executed in sequential order using Jupyter Notebook, Jupyter Lab, or Google Colab.

**Step 1: Data Understanding (`01_data_understanding.ipynb`)**
*   Loads the raw dataset from `data/raw/`.
*   Inspects data types, missing values, and duplicates.

**Step 2: Data Preparation (`02_preprocessing.ipynb`)**
*   Drops the `"No"` identifier column.
*   Splits the data into 80% training and 20% testing sets (using `random_state = 42` for reproducibility).
*   Applies `StandardScaler` fitted *exclusively* on the training data to prevent data leakage.
*   Saves the transformed arrays into `data/processed/`.

**Step 3: Descriptive Analytics and EDA (`03_eda.ipynb`)**
*   Generates initial descriptive statistics and the target distribution histogram.
*   Generates the 4 required visualizations (Correlation Heatmap, Scatterplot, Boxplot, Bar Chart) with proper labels and units.

**Step 4: Individual Modelling (`04_modelling.ipynb`)**
*   Trains the individual Linear Regression model.
*   Evaluates performance using MAE and RMSE against a baseline model.
*   Exports the trained model and scaler into the `app/` folder.

**Step 5: Statistical Inference (`05_inference.ipynb`)**
*   Performs Welch's independent two-sample t-test.

## 💻 How to Run the Deployment Prototype (Streamlit)
The Streamlit app provides an interactive interface allowing users to input property details and receive a real-time price prediction.

1. Ensure the model and scaler files are located inside the `app/` folder.
2. Open your terminal/command prompt and navigate to the `app/` directory:
   ```
   cd app
   ```
3. Launch the Streamlit application:
   ```
   streamlit run app.py
   ```
4. A web browser will open automatically. If not, copy the `Local URL` (`https://rds2s1g2-2real-estate-valuation-app.streamlit.app/`) and paste it into your browser.
