# Personalized Predictive Healthcare System

A Django web app that suggests a possible disease from a person's age, gender and symptoms, and
answers health questions with a Gemini chatbot.

This is a learning project. **It is not a medical tool and must not be used for real diagnosis.**

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [How it works](#how-it-works)
- [The machine learning workflow](#the-machine-learning-workflow)
- [Results](#results)
- [Features](#features)
- [Tech stack](#tech-stack)
- [Key design decisions](#key-design-decisions)
- [Database schema](#database-schema)
- [Setup](#setup)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Current limits](#current-limits)

## The problem

People often search the internet when they feel unwell. The results are general, hard to compare,
and do not consider the person's age, gender or full set of symptoms.

This project explores two ways to give a more personal answer: a machine learning model trained on
symptom data, and a generative AI model.

## The solution

| The user wants to | What the app does |
|---|---|
| Check symptoms with machine learning | Predicts a disease and shows the confidence and precautions |
| Get a written explanation | Asks Gemini for likely causes, precautions and when to see a doctor |
| Ask a health question | Answers in the chatbot, with a medical disclaimer |
| Compare the models | Trains all of them and shows the accuracy of each one |

## How it works

```mermaid
flowchart LR
    U[User] --> D[Django app]
    AD[Admin] --> D
    D --> M[Trained model]
    D --> G[Gemini API]
    D --> DB[(SQLite)]
    T[Training code] --> M
```

1. A user registers, and an admin activates the account.
2. The user enters their age, gender and symptoms.
3. The app prepares these values in the same way as the training data.
4. The trained model predicts the disease and gives a confidence score.
5. The app shows the result with precautions and saves it in the user's history.

The Gemini analysis and chatbot are separate. They send the user's text to Gemini and do not use the
trained model.

## The machine learning workflow

```mermaid
flowchart LR
    C[Symptom dataset] --> P[Encode and scale]
    P --> S[Split 80 / 20]
    S --> M[Train 7 models]
    S --> V[Train a voting ensemble]
    M --> B[Keep the most accurate]
    V --> B
```

| Step | What happens |
|---|---|
| Load | Reads 30,000 rows with age, gender, 7 symptoms and one of 50 diseases |
| Encode | Turns gender and disease into numbers, and each symptom into its own yes/no column |
| Scale | Puts all columns on a similar scale |
| Split | Keeps 80% for training and 20% for testing, with the same share of each disease |
| Train | Trains Decision Tree, Random Forest, Naive Bayes, Logistic Regression, KNN, SVM and XGBoost |
| Vote | Averages the probabilities of the 7 models (soft voting) |
| Save | Saves the model with the best test accuracy for the app to use |

The code is in [users/train_models.py](users/train_models.py).

## Results

The best model was SVM, with **90.6% accuracy** on the 20% test data.

| Model | Accuracy |
|---|---|
| SVM | 90.6% |
| Logistic Regression | 90.5% |
| XGBoost | 90.5% |
| Voting ensemble | 90.3% |
| Random Forest | 84.4% |
| KNN | 55.0% |
| Naive Bayes | 42.3% |
| Decision Tree | 8.3% |

**Note:** about two thirds of the rows are duplicates, so many test rows also appear in the training
data. Without duplicates, every model scores only 2 to 3%, which is close to guessing. The next step
is a better dataset.

## Features

**For users**

- **Disease prediction** from age, gender and up to 7 symptoms, with a confidence score
- **Gemini analysis** of up to 5 symptoms
- **Health chatbot** on both prediction pages
- **Dashboard** with the number of predictions and the 3 latest ones
- **Dataset and training pages** to view sample rows and compare the models

**For the admin**

- **Dashboard** with the number of active, waiting and blocked users
- **User management:** activate, block, unblock or delete an account

## Tech stack

| Tool | Used for |
|---|---|
| Python | The programming language |
| Django | Web pages, forms, sessions and database access |
| Scikit-learn | Data preparation, 6 of the models and the voting ensemble |
| XGBoost | The seventh model |
| Pandas and NumPy | Loading and preparing the data |
| Joblib | Saving and loading the trained models |
| Gemini API | The written analysis and the chatbot |
| SQLite | Users and prediction history |
| HTML, CSS and Bootstrap | The user interface |

## Key design decisions

- **Several models are compared, not just one.** The app uses the one with the best test accuracy.
- **Training and prediction use the same preparation.** The encoders, scaler and column order are
  saved with the model, so a new input has the same format as the training data.
- **The two AI parts are independent.** Without a Gemini key, the machine learning prediction still
  works.
- **The API key stays out of the code.** It is read from a `.env` file that Git ignores.

## Database schema

The app has 2 tables of its own, defined in [users/models.py](users/models.py).

```mermaid
erDiagram
    UserRegistrations ||--o{ PredictionHistory : makes

    UserRegistrations {
        int id PK
        string name
        string loginid UK
        string password
        string mobile UK
        string email UK
        string locality
        datetime date_joined
        string status
    }
    PredictionHistory {
        int id PK
        int user_id FK
        string predicted_disease
        float confidence
        datetime created_at
    }
```

| Table | What it stores |
|---|---|
| `UserRegistrations` | User details and account status: waiting, activated or blocked |
| `PredictionHistory` | Each machine learning prediction, with its confidence and time |

In SQLite, the second table is named `users_predictionhistory`.

## Setup

The dataset and trained models are not in this repository, and **the app needs these files in the
`media/` folder to start**:

- `best_model.pkl`, `scaler.pkl`, `label_encoders.pkl` and `disease_encoder.pkl` to start the app
- `gender_encoder.pkl` and `feature_columns.pkl` to make predictions
- `final_dataset_30000.csv` for the dataset and training pages

With those files ready:

1. Download the project:

   ```
   git clone https://github.com/Tarunvarma07/personalized-healthcare-system.git
   cd personalized-healthcare-system
   ```

2. Add the files above to a folder named `media`.

3. Install the packages:

   ```
   pip install -r requirements.txt
   ```

4. Copy the example settings file (on Windows Command Prompt, use `copy` instead of `cp`):

   ```
   cp .env.example .env
   ```

   Then open `.env` and set `GEMINI_API_KEY` to your
   [Gemini API key](https://aistudio.google.com/apikey).

5. Create the database and start the app:

   ```
   python manage.py migrate
   python manage.py runserver
   ```

## Usage

1. Open http://127.0.0.1:8000 and choose **Sign Up** to create an account.
2. Choose **Admin** and log in with `admin` / `admin`, a fixed login for this local demo. Activate
   the new account.
3. Choose **Sign In** and log in as the user.
4. Open **ML Prediction** and enter an age, a gender and symptoms, such as `Chills` and `Ear pain`.
5. Open **Gen-AI Prediction** for the Gemini analysis, or ask the chatbot a question.

The **Training** page trains every model again as soon as it opens. This can take more than an hour
with the full dataset, and it replaces the saved models.

## Project structure

```
personalized-healthcare-system/
├── Personalized_Predictive_Healthcare_Using_ML _Generative_AI/
│   ├── settings.py                 # Django settings, loads .env
│   └── urls.py                     # All page addresses
├── users/
│   ├── models.py                   # Database tables
│   ├── views.py                    # Login, prediction, Gemini analysis and chatbot
│   └── train_models.py             # Trains and compares the models
├── admins/
│   └── views.py                    # Admin login and user management
├── Templates/                      # HTML pages
├── static/                         # CSS, JavaScript and images
├── .env.example                    # Example settings
├── manage.py                       # Runs Django commands
└── requirements.txt
```

## Current limits

- **The predictions are not reliable**, because of the duplicate rows explained in the results.
- Symptoms must be spelled as in the dataset. The model ignores a symptom it does not know.
- **It is only for local use.** Passwords are not hashed, and the admin pages do not check for a
  login. Do not use a real password or put the app online.
- The model accuracy on the user dashboard (90%) is a fixed value, not a live one.
- There are no automated tests yet.
