

#!.import libraries
import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model   import LogisticRegression
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED=42
MODEL_FILE='iris_model.joblib'

#2. Load the iris dataset

def load_data():

    iris = load_iris(as_frame=True)
    return iris.data, iris.target,iris.target_names

#explore the dataset
def explore_data(X,y,names):
    print("First 5 rows of the dataset:")
    print(X.head())
    print("\nTarget variable distribution:")
    print(y.value_counts())
    print("\nTarget names:")
    print(names)

    print("Shape:", X.shape)
    print("Missing values:",X.isnull().sum().sum() )
    print(X.describe().round(2))

    # Visualize the data
    plt.figure(figsize=(10,6))
    for label,name in  enumerate(names):
        rows = X[y==label]
        plt.scatter(rows.iloc[:,0],rows.iloc[:,1],label=name)
        plt.xlabel(X.columns[2])
        plt.ylabel(X.columns[3])
        plt.title("Iris Petals")
        plt.legend()
        plt.savefig('iris_scatter_plot.png')
    plt.title("Iris Classification ")    
    plt.show()


#get candidates
def get_candidates():
    return {
        "KNN": (KNeighborsClassifier(),
        {"model__n_neighbors": [3,5,7,9,11]}),
        "Logistic Regression": (LogisticRegression(max_iter=1000),
        {"model__C": [0.1, 1.0, 10.0]}),

        "SVM": (SVC(),
        {"model__C": [0.1, 1.0, 10.0],
         "model__kernel": ["linear", "rbf"]}),
         "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
        {"model__max_depth": [None, 2, 3, 4,None]}),
    }

#compare models
def compare_models(X_train,y_train):
    #tune every model with cross validation and return the best model
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    results,searches=[],{}

    for name,(estimator,params) in get_candidates().items():
        pipe=Pipeline([('scaler',StandardScaler()),('model',estimator)])
        search=GridSearchCV(pipe,params,cv=folds,scoring='accuracy',n_jobs=-1)
        search.fit(X_train,y_train)
        searches[name]=search
        results.append({"Model":name,"Best Score":search.best_score_,"Best Params":search.best_params_})

    table=pd.DataFrame(results).sort_values(by='Best Score',ascending=False)      
    print("\nModel Comparison:")
    print(table)
    print(table.to_csv('model_comparison.csv',index=False))
    best_name=table.iloc[0]['Model']
    return searches[best_name].best_estimator_

#evaluation
def evaluate_model(model,X_test,y_test,names):
    pred=model.predict(X_test)
    print("\nClassification Report:")
    print("\n Test Accuracy:",round(accuracy_score(y_test,pred),3))
    print(classification_report(y_test,pred,target_names=names))

    output=X_test.copy()
    output['Actual']=names[y_test.to_numpy()]
    output['Predicted']=names[pred]
    output.to_csv('predictions.csv',index=False)

    classification_report(y_test,pred,target_names=names,output_dict=True)
    report=classification_report(y_test,pred,target_names=names,output_dict=True)
    report_df=pd.DataFrame(report).transpose()
    report_df.to_csv('classification_report.csv',index=True)
    print(report_df.to_csv('classification_report.csv',index=False))

    ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=names,  cmap="viridis")
    plt.savefig('confusion_matrix.png',dpi=150)
    plt.title('Confusion Matrix')
    plt.show()



#take input from user and predict the class of iris flower
def ask_measurements(feature):
   while True:
       try:
           value=float(input(f"{feature}: "))

           if value>0:
               return value
       except ValueError:
            print(" Please enter a positive value.")   


#predict the class of iris flower based on user input
def predict_flower(model,columns,names):
    while input("\n Do you want to predict the class of an iris flower? (y/n): ").lower()=='y':
       row=pd.DataFrame([[ask_measurements(col) for col in columns]],columns=columns)
       row_species=names[model.predict(row)[0]]
       print("Species predicted:",row_species)    



def main():
    #load data
    X,y,names=load_data()

    #explore data
    explore_data(X,y,names)

    #split data into train and test sets
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=SEED,stratify=y)
    
    #compare models and get the best model
    best_model=compare_models(X_train,y_train)

    #evaluate the best model on the test set
    evaluate_model(best_model,X_test,y_test,names)

    #save the best model to disk
    joblib.dump(best_model,MODEL_FILE)
    print(f"\nBest model saved to {MODEL_FILE}")

    #predict the class of iris flower based on user input
    if sys.stdin.isatty():
        predict_flower(best_model,X.columns,names)

if __name__=="__main__":
   main()