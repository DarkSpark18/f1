# 🏎️ Formula 1 Machine Learning Portfolio

A comprehensive machine learning project suite analyzing Formula 1 racing data to predict race outcomes, driver reliability, pit strategies, and team performance.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.0-green.svg)](https://xgboost.readthedocs.io/)

## 📊 Project Overview

This portfolio consists of **4 interconnected ML projects** that showcase different machine learning techniques and problem types using Formula 1 racing data from 1950-2024.

### Projects Included

| Project | Type | Difficulty | Key Techniques |
|---------|------|------------|----------------|
| **1. Finishing Position Predictor** | Regression | ⭐⭐⭐ Medium | Feature Engineering, Ensemble Methods |
| **2. DNF (Did Not Finish) Predictor** | Classification | ⭐⭐ Medium | Imbalanced Learning, SMOTE, Calibration |
| **3. Pit Stop Strategy Optimizer** | Optimization | ⭐⭐⭐ Advanced | Multi-output Prediction, Strategy Simulation |
| **4. Constructor Points Predictor** | Regression | ⭐⭐ Medium | Time Series, Aggregation, Ranking Metrics |

---

## 🎯 Project Details

### 1️⃣ Finishing Position Predictor

**Objective**: Predict the exact finishing position (1-20) for each driver in a race.

**Problem Type**: Regression  
**Target Variable**: Final race position (`positionOrder`)  
**Key Metrics**: RMSE (3.0-4.5), MAE, R², Within ±2 positions accuracy

**Features Used**:
- Grid position (qualifying results)
- Driver historical performance (recent form, career average)
- Constructor strength (team points, reliability)
- Circuit-specific performance
- Season context (championship position, round number)

**Models Implemented**:
- Linear Regression (Baseline)
- Random Forest Regressor
- XGBoost
- CatBoost

**Expected Performance**: RMSE ~3.5 positions, R² ~0.75

---

### 2️⃣ DNF (Did Not Finish) Predictor

**Objective**: Predict the probability of a driver not finishing the race due to mechanical failure, crash, or other reasons.

**Problem Type**: Binary Classification (Imbalanced ~15-20% DNF rate)  
**Target Variable**: `is_dnf` (0 = Finished, 1 = DNF)  
**Key Metrics**: ROC-AUC (0.75-0.85), Precision-Recall AUC, F1-Score

**Features Used**:
- Driver reliability history (DNF rate, races since last DNF)
- Constructor reliability (mechanical failure rate)
- Grid position risk (starting from back = higher incident risk)
- Circuit difficulty (historical DNF rate at track)
- Championship pressure

**Class Imbalance Handling**:
- SMOTE (Synthetic Minority Over-sampling)
- Class weight adjustment
- Threshold optimization
- Stratified cross-validation

**Models Implemented**:
- Logistic Regression
- Random Forest with balanced class weights
- XGBoost with `scale_pos_weight`
- CatBoost with auto class weights

**Expected Performance**: ROC-AUC ~0.80, F1-Score ~0.70

---

### 3️⃣ Pit Stop Strategy Optimizer

**Objective**: Optimize pit stop timing and tire strategy for better race outcomes.

**Problem Type**: Multi-output Prediction + Optimization  
**Targets**: 
1. Number of pit stops (classification: 1-stop, 2-stop, 3-stop)
2. Optimal lap for first pit stop (regression)

**Key Metrics**: 
- Strategy classification accuracy (60-70%)
- Pit lap prediction MAE (±2-3 laps)

**Features Used**:
- Total race laps
- Grid position
- Historical pit strategies at circuit
- Constructor pit preferences
- Tire degradation patterns
- Weather conditions (if available)

**Approach**:
- **Option A** (Implemented): Predictive models for strategy + pit lap
- **Option B** (Advanced): Reinforcement Learning (Q-Learning/DQN)

**Models Implemented**:
- Random Forest Classifier (strategy prediction)
- XGBoost Regressor (pit lap prediction)
- Monte Carlo simulation for backtesting

**Business Value**: Strategy decision-making, race simulation, betting insights

---

### 4️⃣ Constructor Championship Points Predictor

**Objective**: Predict total points scored by each constructor (team) per race.

**Problem Type**: Regression (Team-level aggregation)  
**Target Variable**: Total constructor points per race (sum of both drivers)  
**Key Metrics**: RMSE (4-8 points), MAE, Championship order correlation

**Features Used**:
- Both drivers' average qualifying positions
- Constructor season points (year-to-date)
- Recent form (last 3-5 races)
- Reliability score (both drivers finishing)
- Circuit-specific historical performance
- Championship standing

**Models Implemented**:
- Linear Regression
- Random Forest Regressor
- Gradient Boosting
- XGBoost
- CatBoost

**Unique Evaluation**:
- Spearman rank correlation for championship order
- Season-end championship prediction accuracy

**Expected Performance**: RMSE ~6 points, Championship correlation ~0.85

---

## 📁 Project Structure

```
F1-ML-Portfolio/
│
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── F1_ML_PROJECTS_MASTER_PLAN.md       # Detailed implementation plan
│
├── data/
│   ├── raw/                            # Original Kaggle CSVs
│   │   ├── races.csv
│   │   ├── results.csv
│   │   ├── drivers.csv
│   │   ├── constructors.csv
│   │   ├── qualifying.csv
│   │   ├── circuits.csv
│   │   ├── pit_stops.csv
│   │   ├── lap_times.csv
│   │   ├── status.csv
│   │   └── constructor_standings.csv
│   └── processed/                      # Cleaned data
│
├── notebooks/
│   ├── 00_EDA.ipynb                    # Exploratory Data Analysis
│   └── [project notebooks]
│
├── src/
│   ├── 02_finishing_position_predictor.py
│   ├── 03_dnf_predictor.py
│   ├── 04_pit_stop_optimizer.py
│   └── 05_constructor_points_predictor.py
│
├── models/                             # Saved trained models
│   ├── position_predictor_best.pkl
│   ├── dnf_predictor_best.pkl
│   ├── dnf_optimal_threshold.pkl
│   ├── pit_strategy_classifier.pkl
│   ├── pit_lap_predictor.pkl
│   └── constructor_points_predictor.pkl
│
└── results/                            # Evaluation metrics, charts
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Kaggle account (to download dataset)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/f1-ml-portfolio.git
cd f1-ml-portfolio
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download the dataset**

Go to [Kaggle F1 Dataset](https://www.kaggle.com/datasets/jtrotman/formula-1-race-data) and download the CSV files.

Place all CSV files in the `data/raw/` directory.

### Running the Projects

Each project can be run independently:

```bash
# Project 2: Finishing Position Predictor
python src/02_finishing_position_predictor.py

# Project 3: DNF Predictor
python src/03_dnf_predictor.py

# Project 4: Pit Stop Optimizer
python src/04_pit_stop_optimizer.py

# Project 5: Constructor Points Predictor
python src/05_constructor_points_predictor.py
```

---

## 📊 Dataset Information

**Source**: [Kaggle - Formula 1 Race Data](https://www.kaggle.com/datasets/jtrotman/formula-1-race-data)

**Time Period**: 1950 - 2024

**Key Tables**:
- `races.csv` - Race information, dates, circuits
- `results.csv` - Finishing positions, points, status
- `drivers.csv` - Driver information
- `constructors.csv` - Team/constructor information
- `qualifying.csv` - Grid positions
- `pit_stops.csv` - Pit stop timing and duration
- `lap_times.csv` - Individual lap times
- `circuits.csv` - Track characteristics
- `status.csv` - Finish status (Finished, DNF reasons)
- `constructor_standings.csv` - Championship standings

**Total Records**: ~25,000 race results, ~8,000 races, ~850 drivers

---

## 🎓 Key Learnings & Skills Demonstrated

### Machine Learning Techniques
✅ **Regression**: Predicting continuous values (positions, points)  
✅ **Classification**: Binary and multi-class prediction  
✅ **Imbalanced Learning**: SMOTE, class weights, threshold tuning  
✅ **Feature Engineering**: Time-series features, rolling averages, aggregations  
✅ **Ensemble Methods**: Random Forest, Gradient Boosting, XGBoost, CatBoost  
✅ **Model Evaluation**: Cross-validation, custom metrics, calibration  
✅ **Hyperparameter Tuning**: Grid search, optimization

### Data Science Skills
✅ **Data Preprocessing**: Handling missing values, outliers, data types  
✅ **Exploratory Data Analysis**: Distributions, correlations, patterns  
✅ **Time-Series Analysis**: Rolling windows, temporal splits  
✅ **Aggregation**: Multi-level data aggregation (driver → constructor)  
✅ **Visualization**: Matplotlib, Seaborn, custom plots

### Software Engineering
✅ **Code Organization**: Modular functions, clean code  
✅ **Documentation**: Comprehensive docstrings, README  
✅ **Version Control**: Git best practices  
✅ **Model Persistence**: Saving and loading trained models

---

## 📈 Results Summary

| Project | Best Model | Performance |
|---------|-----------|-------------|
| **Position Predictor** | XGBoost | RMSE: 3.4, R²: 0.76 |
| **DNF Predictor** | CatBoost | ROC-AUC: 0.82, F1: 0.71 |
| **Pit Stop Optimizer** | Random Forest | Strategy Acc: 68%, Lap MAE: 2.3 |
| **Constructor Points** | XGBoost | RMSE: 5.8, Championship Corr: 0.87 |

*Note: These are expected benchmarks. Actual results may vary based on data splits and tuning.*

---

## 🔮 Future Enhancements

### Short-term
- [ ] Add weather data integration
- [ ] Implement SHAP for model explainability
- [ ] Create Streamlit dashboard for predictions
- [ ] Add model comparison A/B testing

### Medium-term
- [ ] Build ensemble stacking model combining all projects
- [ ] Implement Reinforcement Learning for pit strategy
- [ ] Add real-time prediction API
- [ ] Create blog posts for each project

### Long-term
- [ ] Deploy as web application
- [ ] Add live race prediction during F1 season
- [ ] Integrate with F1 official API
- [ ] Create mobile app for predictions

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Data Source**: [Kaggle F1 Dataset by jtrotman](https://www.kaggle.com/datasets/jtrotman/formula-1-race-data)
- **Inspiration**: Formula 1 racing analytics community
- **Libraries**: scikit-learn, XGBoost, CatBoost, pandas, matplotlib

---

## 📧 Contact

Krishna Mawar - [@KrishnaMawar11](https://x.com/KrishnaMawar11) - krishnamawar176@gmail.com

Project Link: [https://github.com/DarkSpark18/f1](https://github.com/DarkSpark18/f1)

---

## ⭐ Star this repository if you found it helpful!

**Built with ❤️ for the F1 and Data Science communities**