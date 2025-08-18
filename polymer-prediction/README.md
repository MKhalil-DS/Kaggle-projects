## Polymer properties prediction

Project for predicting five key polymer properties based on the polymer's molecular structure.

* The data are mostly from the Kaggle competition ["NeurIPS - Open Polymer Prediction 2025"](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/)  
  then complemented by external published datasets.
* The notebook 'polymer-prediction.ipynb' contains the EDA, feature engineering, and model training (RandomForestRegressor with hyperparameters tuned using optuna).
* The model has been deployed using FastAPI, Docker, and AWS with code available in the 'deployment' directory.
* The frontend UI is hosted on [HuggingFace Spaces](https://huggingface.co/spaces/mkhalil-ds/polymers-streamlit) using Streamlit, with code available at [this repo](https://huggingface.co/spaces/mkhalil-ds/polymers-streamlit/tree/main).
