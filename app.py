from flask import Flask, render_template
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
import os

app = Flask(__name__)

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv('train.csv')

# =========================
# DATA CLEANING
# =========================

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# =========================
# CREATE STATIC FOLDER
# =========================

if not os.path.exists('static'):
    os.makedirs('static')

# =========================
# GRAPH 1 - SURVIVAL COUNT
# =========================

plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.savefig('static/survival.png')
plt.close()

# =========================
# GRAPH 2 - GENDER SURVIVAL
# =========================

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Gender vs Survival')
plt.savefig('static/gender.png')
plt.close()

# =========================
# GRAPH 3 - PASSENGER CLASS
# =========================

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title('Passenger Class vs Survival')
plt.savefig('static/class.png')
plt.close()

# =========================
# GRAPH 4 - AGE DISTRIBUTION
# =========================

plt.figure(figsize=(6,4))
plt.hist(df['Age'], bins=20)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.savefig('static/age.png')
plt.close()

# =========================
# HOME PAGE
# =========================

@app.route('/')
def home():

    total = len(df)
    survived = int(df['Survived'].sum())
    male = len(df[df['Sex'] == 'male'])
    female = len(df[df['Sex'] == 'female'])

    return render_template(
        'index.html',
        total=total,
        survived=survived,
        male=male,
        female=female
    )

# =========================
# RUN APP
# =========================

if __name__ == '__main__':
  app.run(host='0.0.0.0', port=5000, debug=True)