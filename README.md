FAKE NEWS DETECTION USING MACHINE LEARNING (PYTHON)

------------------------------------------------------------
PROJECT OVERVIEW
------------------------------------------------------------
This project is a machine learning based Fake News Detection system that classifies
news articles as REAL or FAKE using Natural Language Processing (NLP) techniques.
The system is designed to be realistic, explainable, and internship-ready, focusing
on correct ML practices rather than forced predictions.

The model is trained on full-length news articles and includes safeguards to avoid
unreliable predictions on very short text inputs such as headlines.


------------------------------------------------------------
DATASET DETAILS
------------------------------------------------------------
Source:
- Fake.csv
- True.csv

Dataset Description:
The dataset consists of news articles collected from reliable and unreliable sources.

Columns Used:
- title (optional)
- text (main news content)
- subject
- date

Target Variable:
- label
  0 -> Fake News
  1 -> Real News

Dataset Size:
- Total records: ~44,000+
- Fake news articles: ~23,000
- Real news articles: ~21,000

The dataset is well-balanced, making accuracy and evaluation metrics reliable.


------------------------------------------------------------
TECHNOLOGIES USED
------------------------------------------------------------
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib


------------------------------------------------------------
PROJECT STRUCTURE
------------------------------------------------------------
fake_news_detection/
|
|-- train_model.py        -> Trains the model and saves artifacts
|-- evaluate_model.py     -> Evaluates model performance
|-- visualize_data.py     -> Generates exploratory data analysis plots
|-- predict_news.py       -> Predicts whether a news article is Fake or Real
|
|-- Fake.csv              -> Fake news dataset
|-- True.csv              -> Real news dataset
|-- fake_news_model.pkl   -> Trained ML model
|-- vectorizer.pkl        -> TF-IDF vectorizer
|-- requirements.txt
|-- README.txt


------------------------------------------------------------
INSTALLATION
------------------------------------------------------------
1. Clone or download the project folder
2. Navigate to the project directory
3. Install required dependencies:

   pip install -r requirements.txt


------------------------------------------------------------
MODEL BUILDING PIPELINE
------------------------------------------------------------
1. Data Cleaning:
   - Lowercasing text
   - Removing punctuation, numbers, and stopwords

2. Feature Extraction:
   - TF-IDF Vectorization

3. Model:
   - Logistic Regression classifier

4. Evaluation Strategy:
   - Train-test split
   - Classification report
   - Confusion matrix

5. Model Persistence:
   - Model and vectorizer saved using Joblib


------------------------------------------------------------
VISUALIZATIONS (EDA)
------------------------------------------------------------
The following graphs are generated to understand data and model behavior:

1. Fake vs Real News Distribution
   - Shows dataset balance

2. Text Length Distribution
   - Compares article lengths of fake and real news
   - Explains why short texts are unreliable for prediction

3. Confusion Matrix
   - Displays true positives, false positives, true negatives, and false negatives


------------------------------------------------------------
MODEL PERFORMANCE
------------------------------------------------------------
- Accuracy: ~99%
- Precision, Recall, F1-score: High and balanced
- Very low misclassification rate

The model performs well on full-length articles and avoids forced predictions
on insufficient input text.


------------------------------------------------------------
HOW TO RUN THE PROJECT
------------------------------------------------------------

Step 1: Train the model (run once)
---------------------------------
python train_model.py

This creates:
- fake_news_model.pkl
- vectorizer.pkl


Step 2: Evaluate the model
-------------------------
python evaluate_model.py

Outputs:
- Classification report
- Confusion matrix


Step 3: Visualize data
---------------------
python visualize_data.py

Outputs:
- Fake vs Real distribution
- Text length distribution


Step 4: Predict news authenticity
---------------------------------
python predict_news.py

Instructions:
- Paste a full news paragraph (15+ words recommended)
- Short headlines are intentionally rejected to avoid unreliable predictions


------------------------------------------------------------
IMPORTANT DESIGN DECISION
------------------------------------------------------------
Short news headlines are NOT classified.

Reason:
The model is trained on full news articles. Predicting on very short text can lead
to unreliable results. Therefore, a minimum word threshold and probability-based
decision logic is implemented.

This makes the system more robust and realistic.


------------------------------------------------------------
CONCLUSION
------------------------------------------------------------
This project demonstrates a complete NLP and machine learning workflow:
- Data preprocessing
- Feature engineering
- Model training and evaluation
- Explainable predictions
- Real-world limitations handling

It is suitable for internships, academic evaluation, and resume projects.


------------------------------------------------------------
AUTHOR
------------------------------------------------------------
Aditya Seswani
