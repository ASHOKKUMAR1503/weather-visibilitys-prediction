
# 🌦️ Weather Visibility Prediction Using Machine Learning

## 📌 Project Overview

The Weather Visibility Prediction project is a Machine Learning-based application designed to predict weather visibility using historical weather data and real-time weather API integration.

This project analyzes weather conditions and compares multiple Machine Learning algorithms to identify the best prediction model.

## 🎯 Objectives

- Predict weather visibility based on weather conditions.
- Analyze historical weather data.
- Integrate a Live Weather API.
- Compare five Machine Learning algorithms.
- Display prediction results through an interactive web dashboard.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- FastAPI
- HTML
- CSS
- JavaScript
- Weather API

## 🤖 Machine Learning Algorithms

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. K-Nearest Neighbors (KNN)
5. Support Vector Regression (SVR)

## 📊 Input Features

- Temperature (°C)
- Humidity (%)
- Wind Speed (km/h)
- Wind Bearing (degrees)

## 📈 Project Features

- Historical Weather Data Analysis
- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Selection
- Five ML Model Comparisons
- Best Model Prediction
- Live Weather API Integration
- Interactive Web Dashboard
- Real-Time Weather Information

## 📂 Project Structure

```text
Weather_Visibility_Prediction/
│
├── dataset/
├── models/
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── train_model.py
├── main.py
├── eda.py
├── feature_selection.py
├── decision_tree.py
├── knn_regression.py
├── linear_regression.py
├── random_forest.py
├── svm.py
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/ASHOKKUMAR1503/Weather_Visibility_Prediction.git
```

Navigate to the project folder:

```bash
cd Weather_Visibility_Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

Open the frontend in your browser using your local frontend setup.

## 🌐 Live Weather API

The application integrates a weather API to retrieve current weather conditions and use the available input features for visibility prediction.

## 📌 Expected Output

- Current Weather Information
- Temperature and Humidity
- Wind Speed and Wind Direction
- Predicted Weather Visibility
- Comparison of Five ML Algorithms
- Best Model Prediction

## 🚀 Future Enhancements

- Improve prediction accuracy using advanced ML models.
- Integrate additional real-time weather sources.
- Deploy the application to a cloud platform.
- Add weather forecasting for multiple locations.
- Improve dashboard visualization.

## 👨‍💻 Developed By

**K Ashokkumar**

Data Analytics & Machine Learning Project

GitHub: https://github.com/ASHOKKUMAR1503
