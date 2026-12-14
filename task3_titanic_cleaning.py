# task3_titanic_cleaning.py
import pandas as pd
import numpy as np
import re

def get_title(name):
    m = re.search(r", (.*?)\.", name)
    return m.group(1) if m else 'Unknown'

def simplify_title(t):
    if t in ['Mr','Mrs','Miss','Master']:
        return t
    if t in ['Mlle','Ms']:
        return 'Miss'
    if t in ['Mme']:
        return 'Mrs'
    return 'Other'

def main():
    df = pd.read_csv('titanic.csv')
    df.drop_duplicates(inplace=True)
    if 'Embarked' in df.columns:
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    if 'Age' in df.columns:
        df['Age'].fillna(df.groupby(['Pclass','Sex'])['Age'].transform('median'), inplace=True)
    if 'Fare' in df.columns:
        df['Fare'].fillna(df['Fare'].median(), inplace=True)
    if 'Name' in df.columns:
        df['Title'] = df['Name'].apply(get_title).apply(simplify_title)
    df['FamilySize'] = df.get('SibSp',0) + df.get('Parch',0) + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].map({'male':0,'female':1})
    df = pd.get_dummies(df, columns=[c for c in ['Embarked','Title'] if c in df.columns], drop_first=True)
    drop_cols = [c for c in ['PassengerId','Name','Ticket','Cabin'] if c in df.columns]
    if drop_cols:
        df.drop(drop_cols, axis=1, inplace=True)
    df.to_csv('titanic_cleaned.csv', index=False)
    print('Saved titanic_cleaned.csv')

if __name__ == '__main__':
    main()
