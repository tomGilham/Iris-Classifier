{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "29a075b5-ccee-4f48-a88d-d6c1b53f320d",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'] ['setosa' 'versicolor' 'virginica']\n",
      "Loading saved model...\n",
      "Predictions: [1 0 2 1 1]\n",
      "True labels: [1 0 2 1 1]\n",
      "Accuracy: 1.0\n"
     ]
    }
   ],
   "source": [
    "from sklearn.datasets import load_iris\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.tree import DecisionTreeClassifier\n",
    "from sklearn.metrics import accuracy_score, confusion_matrix\n",
    "import seaborn as sns\n",
    "import matplotlib.pyplot as plt\n",
    "import joblib\n",
    "import os\n",
    "\n",
    "iris = load_iris()\n",
    "X = iris.data\n",
    "y = iris.target\n",
    "print(iris.feature_names, iris.target_names)\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "model_filename = 'decision_tree_model.joblib'\n",
    "\n",
    "if os.path.exists(model_filename):\n",
    "    # Load the model\n",
    "    print(\"Loading saved model...\")\n",
    "    model = joblib.load(model_filename)\n",
    "else:\n",
    "   \n",
    "    print(\"Training model...\")\n",
    "    model = DecisionTreeClassifier(random_state=42)\n",
    "    model.fit(X_train, y_train)\n",
    "    joblib.dump(model, model_filename)\n",
    "    print(f\"Model saved to {outputs}\")\n",
    "os.makedirs(\"outputs\", exist_ok=True)\n",
    "\n",
    "joblib.dump(model, \"outputs/model.joblib\")\n",
    "\n",
    "import os\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.metrics import confusion_matrix, accuracy_score\n",
    "\n",
    "y_pred = model.predict(X_test)\n",
    "print(\"Predictions:\", y_pred[:5])\n",
    "print(\"True labels:\", y_test[:5])\n",
    "\n",
    "accuracy = accuracy_score(y_test, y_pred)\n",
    "print(\"Accuracy:\", accuracy)\n",
    "\n",
    "cm = confusion_matrix(y_test, y_pred)\n",
    "\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', \n",
    "            xticklabels=iris.target_names, \n",
    "            yticklabels=iris.target_names)\n",
    "plt.xlabel('Predicted')\n",
    "plt.ylabel('Actual')\n",
    "plt.title('Confusion Matrix')\n",
    "\n",
    "os.makedirs(\"outputs\", exist_ok=True)\n",
    "plt.savefig(\"outputs/confusion_matrix.png\")\n",
    "plt.close()\n",
    "\n",
    "# Summary\n",
    "# Iris dataset imported from sklearn, model created to learn sepal length and width, and also petal width and length on three types of flowers from the iris dataset. The model has used a 80 - 20 learn/test split. Based on this split, the model has learnt which flower is which from the data given, with 100% accuracy.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "39dd9ee6-58a9-4832-8c49-5d7ecd1788d9",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "anaconda-2025.06-py3.11",
   "language": "python",
   "name": "conda-env-anaconda-2025.06-py3.11"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.11.11"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
